"""Deterministic preprocessing of ScanObject_Symmetry_Final (.bin + *-sym.txt) to HDF5.

Replicates the exact FPS (1024 points) + UnitSphereNormalization pipeline used by
Symmetria (`utils/preprocess.py`) and ShapeNet (`utils/preprocess_shapenet.py`), while:
  1. Parsing the ScanObjectNN binary format: float32[0] = N, followed by (N, 11) float32
     columns [x, y, z, nx, ny, nz, r, g, b, instance_id, semantic_id].
  2. Extracting foreground object points (`--mode obj_only`, default) using the exact
     unique `instance_id` (col 9) matching `eval_subset_meta.json[stem]["coverage"]`, or
     retaining background clutter (`--mode with_bg`) for clutter-robustness evaluation.
  3. Parsing `*-sym.txt` planes into exact (K, 6) [nx, ny, nz, px, py, pz] float32 arrays
     with unit-normalized normals (storing any 7th score column in group metadata).
  4. Encoding `<orig_id>-<class>-<difficulty>` as HDF5 group keys (plus group attributes)
     so `src.metrics.evaluate` automatically reports breakdowns by class (`by_category`)
     and occlusion/coverage bin (`by_perturbation`: easy / medium / hard).
  5. Running a built-in reflection-symmetry geometric sanity check on the generated HDF5.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset.transforms.UnitSphereNormalization import UnitSphereNormalization

DEFAULT_INPUT_DIR = (
    REPO_ROOT / "data" / "ScanObject_Symmetry_Final" / "ScanObject_Symmetry_Final"
)
DEFAULT_OUTPUT_PATH = (
    REPO_ROOT / "data" / "ScanObject_Symmetry_Final-preproc" / "scanobject.h5"
)


def load_scanobject_bin(bin_path: Path) -> np.ndarray:
    """Read ScanObjectNN .bin file into a float32 array of shape (N, 11)."""
    raw = np.fromfile(bin_path, dtype=np.float32)
    if raw.size < 1:
        raise ValueError(f"Empty binary point cloud: {bin_path}")
    n_points = int(round(float(raw[0])))
    expected_floats = 1 + n_points * 11
    if raw.size != expected_floats:
        raise ValueError(
            f"Unexpected float32 count in {bin_path}: got {raw.size}, "
            f"expected 1 + {n_points} * 11 = {expected_floats}."
        )
    return raw[1:].reshape(n_points, 11)


def extract_foreground_mask(
    arr: np.ndarray,
    expected_coverage: float,
    *,
    tol: float = 2e-4,
) -> tuple[np.ndarray, int]:
    """Identify the unique foreground object instance (col 9) matching metadata coverage."""
    n_total = arr.shape[0]
    inst_ids = arr[:, 9].astype(np.int64)
    uniq_ids, counts = np.unique(inst_ids, return_counts=True)
    ratios = counts / float(n_total)
    diffs = np.abs(ratios - float(expected_coverage))
    matches = np.flatnonzero(diffs <= tol)
    if len(matches) != 1:
        best_i = int(np.argmin(diffs))
        raise ValueError(
            f"Expected unique col9 instance matching coverage={expected_coverage:.4f} "
            f"(tol={tol}), found {len(matches)} matches "
            f"(closest id={int(uniq_ids[best_i])}, ratio={ratios[best_i]:.5f})."
        )
    fg_id = int(uniq_ids[matches[0]])
    return inst_ids == fg_id, fg_id


def parse_scanobject_sym_file(
    sym_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse `*-sym.txt` into (planar[K,6], axis_cont[A,6], axis_disc[D,*], plane_scores[K])."""
    planar: list[list[float]] = []
    plane_scores: list[float] = []
    axis_cont: list[list[float]] = []
    axis_disc: list[list[float]] = []

    if not sym_path.exists():
        raise FileNotFoundError(f"Missing symmetry GT file: {sym_path}")

    lines = [
        ln.strip()
        for ln in sym_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not lines:
        return (
            np.empty((0, 6), dtype=np.float32),
            np.empty((0, 6), dtype=np.float32),
            np.empty((0, 7), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    line_amount = int(lines[0])
    if len(lines) < line_amount + 1:
        raise ValueError(
            f"Declared {line_amount} symmetry entries in {sym_path}, "
            f"but only {len(lines) - 1} lines found."
        )

    for line in lines[1 : line_amount + 1]:
        parts = line.split()
        kind = parts[0]
        if kind == "plane":
            vals = [float(x) for x in parts[1:]]
            if len(vals) < 6:
                raise ValueError(f"Invalid plane line in {sym_path}: {line!r}")
            normal = np.asarray(vals[0:3], dtype=np.float64)
            norm = float(np.linalg.norm(normal))
            if norm <= 1e-8:
                raise ValueError(f"Degenerate zero-norm plane in {sym_path}: {line!r}")
            normal = normal / norm
            point = np.asarray(vals[3:6], dtype=np.float64)
            planar.append([*normal.tolist(), *point.tolist()])
            plane_scores.append(vals[6] if len(vals) >= 7 else float("nan"))
        elif kind == "axis" and parts[-1] == "inf":
            axis_cont.append([float(x) for x in parts[1:7]])
        else:
            axis_disc.append([float(x) for x in parts[1:]])

    p_arr = (
        np.asarray(planar, dtype=np.float32)
        if planar
        else np.empty((0, 6), dtype=np.float32)
    )
    ac_arr = (
        np.asarray(axis_cont, dtype=np.float32)
        if axis_cont
        else np.empty((0, 6), dtype=np.float32)
    )
    ad_arr = (
        np.asarray(axis_disc, dtype=np.float32)
        if axis_disc
        else np.empty((0, 7), dtype=np.float32)
    )
    scores_arr = np.asarray(plane_scores, dtype=np.float32)
    return p_arr, ac_arr, ad_arr, scores_arr


def farthest_point_sampling(
    points: torch.Tensor,
    num_samples: int,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, bool]:
    """Deterministic FPS matching `utils/preprocess_shapenet.py`, optionally accelerated on CUDA."""
    num_points = int(points.shape[0])
    if num_points <= num_samples:
        return points.cpu(), True

    start_idx = int(
        torch.randint(0, num_points, (1,), dtype=torch.long, generator=generator).item()
    )

    compute_device = device if device is not None else torch.device("cpu")
    pts_dev = points.to(compute_device, dtype=torch.float32)
    centroids = torch.empty(num_samples, dtype=torch.long, device=compute_device)
    distances = torch.full(
        (num_points,), float("inf"), dtype=torch.float32, device=compute_device
    )

    farthest = start_idx
    for i in range(num_samples):
        centroids[i] = farthest
        centroid = pts_dev[farthest].unsqueeze(0)
        dist = torch.sum((pts_dev - centroid) ** 2, dim=-1)
        distances = torch.minimum(distances, dist)
        farthest = int(torch.argmax(distances).item())

    return pts_dev[centroids].cpu(), False


def verify_h5_geometry(h5_path: Path) -> dict[str, Any]:
    """Check normalization bounds, plane shapes, and reflection Chamfer on the generated HDF5."""
    gt_medians: list[float] = []
    gt_means: list[float] = []
    wrong_medians: list[float] = []
    max_radii: list[float] = []
    centroid_norms: list[float] = []
    normal_norm_errs: list[float] = []
    by_diff: dict[str, list[float]] = {}
    by_cat: dict[str, list[float]] = {}

    with h5py.File(str(h5_path), "r") as hf:
        n_shapes = len(hf.keys())
        for sid in sorted(hf.keys()):
            grp = hf[sid]
            pts = np.asarray(grp["points"][:], dtype=np.float64)
            planes = np.asarray(grp["planar_symmetries"][:], dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 3:
                raise AssertionError(f"{sid}: invalid points shape {pts.shape}")
            if planes.ndim != 2 or planes.shape[1] != 6:
                raise AssertionError(f"{sid}: invalid planar_symmetries shape {planes.shape}")
            if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(planes))):
                raise AssertionError(f"{sid}: non-finite values detected")

            centroid_norms.append(float(np.linalg.norm(pts.mean(axis=0))))
            max_radii.append(float(np.max(np.linalg.norm(pts, axis=1))))
            diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
            tree = cKDTree(pts)

            diff_label = str(grp.attrs.get("difficulty", "unknown"))
            cat_label = str(grp.attrs.get("category", "unknown"))

            for row in planes:
                n = row[0:3]
                p = row[3:6]
                normal_norm_errs.append(abs(float(np.linalg.norm(n)) - 1.0))
                n_unit = n / np.linalg.norm(n)

                # Reflect normalized points across GT plane
                ref = pts - 2.0 * (((pts - p[None, :]) @ n_unit)[:, None]) * n_unit[None, :]
                dists, _ = tree.query(ref, k=1)
                med_rel = float(np.median(dists)) / diag
                mean_rel = float(np.mean(dists)) / diag
                gt_medians.append(med_rel)
                gt_means.append(mean_rel)
                by_diff.setdefault(diff_label, []).append(med_rel)
                by_cat.setdefault(cat_label, []).append(med_rel)

                # Contrast against an orthogonal 90-degree wrong plane through same point
                aux = np.array([1.0, 0.0, 0.0]) if abs(n_unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                wrong_n = np.cross(n_unit, aux)
                wrong_n /= np.linalg.norm(wrong_n)
                ref_w = pts - 2.0 * (((pts - p[None, :]) @ wrong_n)[:, None]) * wrong_n[None, :]
                dists_w, _ = tree.query(ref_w, k=1)
                wrong_medians.append(float(np.median(dists_w)) / diag)

    summary = {
        "h5_path": str(h5_path.resolve()),
        "n_shapes": n_shapes,
        "n_planes": len(gt_medians),
        "max_centroid_norm": round(max(centroid_norms), 7),
        "radius_min": round(min(max_radii), 7),
        "radius_max": round(max(max_radii), 7),
        "max_normal_norm_err": round(max(normal_norm_errs), 7),
        "gt_refl_median_pct_diag": {
            "median": round(float(np.median(gt_medians)) * 100.0, 3),
            "mean": round(float(np.mean(gt_medians)) * 100.0, 3),
            "p90": round(float(np.percentile(gt_medians, 90)) * 100.0, 3),
        },
        "gt_refl_mean_pct_diag": {
            "median": round(float(np.median(gt_means)) * 100.0, 3),
            "mean": round(float(np.mean(gt_means)) * 100.0, 3),
            "p90": round(float(np.percentile(gt_means, 90)) * 100.0, 3),
        },
        "wrong_90deg_median_pct_diag": {
            "median": round(float(np.median(wrong_medians)) * 100.0, 3),
            "mean": round(float(np.mean(wrong_medians)) * 100.0, 3),
        },
        "ratio_wrong_over_gt_median": round(
            float(np.median(wrong_medians)) / max(float(np.median(gt_medians)), 1e-9), 2
        ),
        "gt_refl_median_pct_by_difficulty": {
            k: round(float(np.median(v)) * 100.0, 3) for k, v in sorted(by_diff.items())
        },
        "gt_refl_median_pct_by_category": {
            k: round(float(np.median(v)) * 100.0, 3) for k, v in sorted(by_cat.items())
        },
    }
    return summary


def preprocess_scanobject(
    input_dir: Path,
    output_path: Path,
    *,
    mode: str = "obj_only",
    num_points: int = 1024,
    seed: int = 42,
    device_str: str = "auto",
    show_progress: bool = True,
) -> Path:
    """Preprocess ScanObject_Symmetry_Final into a deterministic UnitSphere-normalized HDF5."""
    if mode not in ("obj_only", "with_bg"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'obj_only' or 'with_bg'.")

    meta_path = input_dir / "eval_subset_meta.json"
    dataset_dir = input_dir / "dataset"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing eval_subset_meta.json at {meta_path}")
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Missing dataset/ directory at {dataset_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bin_files = sorted(dataset_dir.rglob("*.bin"))
    if not bin_files:
        raise FileNotFoundError(f"No .bin files found under {dataset_dir}")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    normalizer = UnitSphereNormalization(eps=1.0e-9)
    fps_gen = torch.Generator(device="cpu").manual_seed(int(seed))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    iterator = tqdm(bin_files, desc=f"Preprocessing ScanObject ({mode})") if show_progress else bin_files
    fps_skipped = 0

    with h5py.File(str(output_path), "w") as h5f:
        h5f.attrs["dataset"] = "ScanObject_Symmetry_Final"
        h5f.attrs["mode"] = mode
        h5f.attrs["num_points"] = int(num_points)
        h5f.attrs["seed"] = int(seed)
        h5f.attrs["normalization"] = "UnitSphereNormalization(eps=1e-9)"
        h5f.attrs["shape_id_format"] = "<orig_id>-<category>-<difficulty>"

        for bin_path in iterator:
            orig_id = bin_path.stem
            folder_cls = bin_path.parent.name
            if orig_id not in meta:
                raise KeyError(f"Shape {orig_id!r} not found in {meta_path}")
            entry = meta[orig_id]
            cls = str(entry["class"])
            difficulty = str(entry["difficulty"])
            coverage = float(entry["coverage"])
            if cls != folder_cls:
                raise ValueError(
                    f"Class mismatch for {orig_id}: folder={folder_cls!r} vs meta={cls!r}"
                )
            if any("-" in part for part in (orig_id, cls, difficulty)):
                raise ValueError(
                    f"Unexpected hyphen in metadata components: {(orig_id, cls, difficulty)}"
                )

            shape_id = f"{orig_id}-{cls}-{difficulty}"

            arr = load_scanobject_bin(bin_path)
            fg_mask, fg_inst_id = extract_foreground_mask(arr, coverage)
            n_raw = int(arr.shape[0])
            n_fg = int(fg_mask.sum())

            pts_np = arr[fg_mask, 0:3] if mode == "obj_only" else arr[:, 0:3]
            if pts_np.shape[0] < num_points:
                raise ValueError(
                    f"{shape_id} ({mode}) has only {pts_np.shape[0]} points (< {num_points})."
                )

            sym_path = bin_path.with_name(f"{orig_id}-sym.txt")
            p_sym, ac_sym, ad_sym, plane_scores = parse_scanobject_sym_file(sym_path)
            if p_sym.shape[0] != int(entry["n_planes"]):
                raise ValueError(
                    f"{shape_id}: n_planes mismatch ({p_sym.shape[0]} vs meta {entry['n_planes']})"
                )

            t_points = torch.from_numpy(np.ascontiguousarray(pts_np, dtype=np.float32))
            t_psym = torch.from_numpy(p_sym) if p_sym.shape[0] > 0 else None
            t_acsym = torch.from_numpy(ac_sym) if ac_sym.shape[0] > 0 else None
            t_adsym = torch.from_numpy(ad_sym) if ad_sym.shape[0] > 0 else None

            t_points, skipped = farthest_point_sampling(
                t_points, num_points, generator=fps_gen, device=device
            )
            if skipped:
                fps_skipped += 1

            _, norm_points, norm_psym, norm_acsym, norm_adsym = normalizer(
                0, t_points, t_psym, t_acsym, t_adsym
            )

            grp = h5f.create_group(shape_id)
            grp.create_dataset("points", data=norm_points.numpy().astype(np.float32))
            grp.create_dataset(
                "planar_symmetries",
                data=(
                    norm_psym.numpy().astype(np.float32)
                    if norm_psym is not None
                    else np.empty((0, 6), dtype=np.float32)
                ),
            )
            grp.create_dataset(
                "axis_continue_symmetries",
                data=(
                    norm_acsym.numpy().astype(np.float32)
                    if norm_acsym is not None
                    else np.empty((0, 6), dtype=np.float32)
                ),
            )
            grp.create_dataset(
                "axis_discrete_symmetries",
                data=(
                    norm_adsym.numpy().astype(np.float32)
                    if norm_adsym is not None
                    else np.empty((0, 7), dtype=np.float32)
                ),
            )
            grp.attrs["orig_id"] = orig_id
            grp.attrs["category"] = cls
            grp.attrs["difficulty"] = difficulty
            grp.attrs["coverage"] = coverage
            grp.attrs["source_chamfer"] = float(entry["chamfer"])
            grp.attrs["n_raw_points"] = n_raw
            grp.attrs["n_fg_points"] = n_fg
            grp.attrs["fg_instance_id"] = fg_inst_id
            grp.attrs["mode"] = mode
            grp.attrs["plane_scores"] = plane_scores

    if show_progress:
        print(
            f"Saved {len(bin_files)} shapes ({mode}, N={num_points}, seed={seed}) -> {output_path}"
        )
        if fps_skipped:
            print(f"Notice: {fps_skipped} shapes had <= {num_points} points (FPS skipped).")

    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess ScanObject_Symmetry_Final to deterministic UnitSphere HDF5."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--mode",
        choices=("obj_only", "with_bg"),
        default="obj_only",
        help="obj_only: segment foreground object via col9 (default); with_bg: keep full scan crop.",
    )
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--verify-geometry",
        action="store_true",
        help="Run reflection-symmetry geometric sanity check on all shapes after writing HDF5.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = preprocess_scanobject(
        args.input_dir,
        args.output,
        mode=args.mode,
        num_points=args.num_points,
        seed=args.seed,
        device_str=args.device,
        show_progress=not args.quiet,
    )
    if args.verify_geometry:
        report = verify_h5_geometry(out)
        print("\n=== GEOMETRIC SANITY CHECK ===")
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
