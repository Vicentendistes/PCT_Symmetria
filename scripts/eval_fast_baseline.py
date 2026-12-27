"""Leak-free runner for the official external FAST baseline (``yishailavi11/propose_and_verify``).

Designed to run inside an isolated Python 3.11 environment (``jax``, ``ducc0``, ``scipy``,
``numpy``, ``h5py`` — zero PyTorch or sklearn dependency), emitting standard CSR
``predictions.npz`` files that are scored by ``python -m src.metrics.evaluate --model-type
external --strict-external --epsilon-rate 0.01 --matching-mode closest``.

Two strictly separated variants (never duplicating input points):
  - ``native``: Verbatim upstream ``src_simple.detect.candidate_planes`` with upstream cutoff
    ``p99 <= ACCEPTANCE_THRESHOLD_OVER_DIAGONAL`` (0.014664...).
  - ``adapted_sparse``: Unsupervised N=1024 density-scale adaptation keeping FAST's exact pair
    sampling, centroid offset gate, harmonic smoothing, peak readout, tangent refinement, and
    centroid anchoring, replacing ONLY the 100k-tuned 96^3 voxel witness lookup with exact
    KD-tree witness distances (``sigma_w = max(0.01, 1.5 * median_nn)``) and density-scaled
    acceptance cutoff (``tau = max(0.014664..., 1.5 * p95_nn)``). Never accesses GT.

Subcommands:
    run        Run FAST (``native`` or ``adapted_sparse``) on a split, saving both
               ``predictions.npz`` and ``raw_candidates.npz`` (all candidates + p99 scores).
    calibrate  Freeze a scalar p99 cutoff strictly on ``valid.h5`` (``FAST-valid-cal``).
    apply      Apply a frozen ``valid.h5`` cutoff to ``raw_candidates.npz`` -> ``predictions.npz``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]

DEFAULT_P99_THRESHOLDS: tuple[float, ...] = (
    0.010, 0.014664287354662298, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050, 0.060, 0.080, 0.100, 0.150,
)

_WORKER_MODS: dict[str, Any] | None = None
_WORKER_VARIANT: str = "native"
_WORKER_FAST_SEED: int = 20260929


def _load_metrics_core():
    core_path = REPO / "src" / "metrics" / "core.py"
    spec = importlib.util.spec_from_file_location("_pct_metrics_core_fast", core_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load metrics core from {core_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def infer_split(path: Path) -> str:
    stem = path.stem.casefold()
    return stem if stem in ("train", "valid", "test") else "full"


def refuse_train_split(dataset_path: Path) -> None:
    if infer_split(dataset_path) == "train":
        raise ValueError(f"Refusing to run FAST on training split: {dataset_path}")


def require_valid_split(dataset_path: Path) -> None:
    split = infer_split(dataset_path)
    if split != "valid":
        raise ValueError(
            f"FAST calibration is strictly restricted to valid.h5 (got split={split!r} from {dataset_path})."
        )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_upstream_fast(upstream_dir: Path) -> tuple[dict[str, Any], str]:
    resolved = upstream_dir.expanduser().resolve()
    if not (resolved / "src_simple" / "detect.py").is_file():
        raise FileNotFoundError(
            f"Upstream FAST src_simple not found under {resolved}. "
            "Clone https://github.com/yishailavi11/propose_and_verify and checkout pinned commit."
        )
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    if sys.platform == "win32":
        import ctypes

        sys_msvcp = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "msvcp140.dll"
        if sys_msvcp.is_file():
            ctypes.WinDLL(str(sys_msvcp))

    mods = {
        name: importlib.import_module(f"src_simple.{name}")
        for name in ("constants", "detect", "harmonics", "normalization", "readout", "refinement", "sampling", "voting")
    }
    commit = "unknown"
    try:
        out = subprocess.check_output(
            ["git", "-C", str(resolved), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            commit = out
    except Exception:
        pass
    return mods, commit


def planes_from_fast(fast_planes: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Convert FAST ``Plane(normal, offset, p99)`` objects to ``((P,7), (P,))``."""
    if not fast_planes:
        return np.empty((0, 7), dtype=np.float32), np.empty((0,), dtype=np.float32)
    rows = []
    p99s = []
    for pl in fast_planes:
        n = np.asarray(pl.normal, dtype=np.float64)
        norm = float(np.linalg.norm(n))
        if norm > 0.0:
            n = n / norm
        offset = float(pl.offset)
        p99 = float(pl.p99)
        conf = 1.0 / (1.0 + max(p99, 0.0)) if math.isfinite(p99) else 0.0
        pt = n * offset
        rows.append([n[0], n[1], n[2], pt[0], pt[1], pt[2], conf])
        p99s.append(p99)
    return np.asarray(rows, dtype=np.float32), np.asarray(p99s, dtype=np.float32)


def _unsupervised_nn_stats(normalized_points: np.ndarray) -> tuple[float, float]:
    tree = cKDTree(np.asarray(normalized_points, dtype=np.float64))
    dists, _ = tree.query(normalized_points, k=2, workers=1)
    nn = dists[:, 1]
    return float(np.median(nn)), float(np.quantile(nn, 0.95))


def detect_shape_fast(
    points: np.ndarray,
    mods: dict[str, Any],
    *,
    variant: str,
    fast_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Run ``native`` or ``adapted_sparse`` FAST on one shape.

    Returns ``(accepted_planes (P,7), cand_planes (C,7), cand_p99 (C,), threshold, latency_s)``.
    """
    const = mods["constants"]
    pts = np.asarray(points, dtype=np.float32)
    t0 = time.perf_counter()

    if variant == "native":
        cands = mods["detect"].candidate_planes(pts, seed=fast_seed)
        latency_s = time.perf_counter() - t0
        threshold = float(const.ACCEPTANCE_THRESHOLD_OVER_DIAGONAL)
    elif variant == "adapted_sparse":
        normalized, center, diagonal = mods["normalization"].normalize(pts)
        samples = mods["sampling"].sample_indices(len(pts), fast_seed)
        nn_med, nn_p95 = _unsupervised_nn_stats(normalized)

        voting = mods["voting"]
        normals, offsets = voting.pair_planes(normalized, samples)
        keep = np.abs(offsets) <= const.OFFSET_GATE_OVER_DIAGONAL
        normals_k, offsets_k, samples_k = normals[keep], offsets[keep], samples[keep]

        sigma_w = max(float(const.WITNESS_SIGMA_OVER_DIAGONAL), 1.5 * nn_med)
        histogram = np.zeros((const.LATITUDE_COUNT, const.LONGITUDE_COUNT))
        if len(normals_k) > 0:
            witnesses = normalized[samples_k[:, 2:]]
            signed = np.sum(witnesses * normals_k[:, None], axis=-1) - offsets_k[:, None]
            reflected = witnesses - 2.0 * signed[..., None] * normals_k[:, None]
            tree = cKDTree(np.asarray(normalized, dtype=np.float64))
            dists = tree.query(reflected.reshape(-1, 3), workers=1)[0]
            squared = (dists * dists).reshape(-1, const.WITNESS_COUNT)
            compatibility = np.exp(-squared / (2.0 * sigma_w * sigma_w))
            weights = compatibility.mean(axis=1) ** const.WITNESS_WEIGHT_POWER
            voting.deposit_votes(histogram, normals_k, offsets_k, weights)
            histogram = histogram / max(float(histogram.sum()), const.MASS_NORMALIZATION_EPSILON)

        coefficients = mods["harmonics"].project_and_smooth(histogram)
        directions, graph, full_ids = mods["readout"].projective_icosphere()
        values = mods["harmonics"].synthesize(coefficients, directions)
        original = mods["readout"].select_peaks(values, directions, graph, full_ids)
        refined = mods["refinement"].refine(coefficients, original)
        if len(original) > 0:
            scores = mods["detect"].verification_scores(
                pts, center, diagonal, np.concatenate([original, refined])
            ).reshape(2, -1)
            choose_orig = scores[0] < scores[1]
            best_normals = np.where(choose_orig[:, None], original, refined)
            best_scores = np.min(scores, axis=0)
            cands = [
                mods["detect"].Plane(n, float(n @ center), float(s))
                for n, s in zip(best_normals, best_scores)
            ]
        else:
            cands = []
        latency_s = time.perf_counter() - t0
        threshold = max(float(const.ACCEPTANCE_THRESHOLD_OVER_DIAGONAL), 1.5 * nn_p95)
    else:
        raise ValueError(f"Unknown variant: {variant!r}")

    accepted = [p for p in cands if float(p.p99) <= threshold]
    cand_arr, cand_p99 = planes_from_fast(cands)
    acc_arr, _ = planes_from_fast(accepted)
    return acc_arr, cand_arr, cand_p99, threshold, latency_s


def save_predictions_npz(
    output_path: Path,
    shape_ids: list[str],
    planes_list: list[np.ndarray],
    postprocess_params: dict[str, Any] | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(len(shape_ids) + 1, dtype=np.int64)
    chunks: list[np.ndarray] = []
    cursor = 0
    for i, planes in enumerate(planes_list):
        arr = np.asarray(planes, dtype=np.float32)
        arr = np.empty((0, 7), dtype=np.float32) if arr.size == 0 else arr.reshape(-1, 7)
        chunks.append(arr)
        cursor += arr.shape[0]
        offsets[i + 1] = cursor
    flat = np.concatenate(chunks, axis=0) if chunks and cursor > 0 else np.empty((0, 7), dtype=np.float32)
    payload: dict[str, Any] = {
        "shape_ids": np.asarray(shape_ids, dtype=str),
        "planes": flat,
        "offsets": offsets,
    }
    if postprocess_params is not None:
        payload["postprocess_json"] = np.asarray(json.dumps(postprocess_params, sort_keys=True))
    np.savez_compressed(output_path, **payload)
    return output_path


def save_raw_candidates(
    output_path: Path,
    shape_ids: list[str],
    cand_planes_list: list[np.ndarray],
    cand_p99_list: list[np.ndarray],
    thresholds: list[float],
    latencies: list[float],
    meta: dict[str, Any],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(len(shape_ids) + 1, dtype=np.int64)
    p_chunks: list[np.ndarray] = []
    s_chunks: list[np.ndarray] = []
    cursor = 0
    for i, (pl, p99) in enumerate(zip(cand_planes_list, cand_p99_list)):
        pa = np.asarray(pl, dtype=np.float32)
        pa = np.empty((0, 7), dtype=np.float32) if pa.size == 0 else pa.reshape(-1, 7)
        sa = np.asarray(p99, dtype=np.float32).reshape(-1)
        assert len(pa) == len(sa)
        p_chunks.append(pa)
        s_chunks.append(sa)
        cursor += len(pa)
        offsets[i + 1] = cursor
    flat_p = np.concatenate(p_chunks, axis=0) if p_chunks and cursor > 0 else np.empty((0, 7), dtype=np.float32)
    flat_s = np.concatenate(s_chunks, axis=0) if s_chunks and cursor > 0 else np.empty((0,), dtype=np.float32)
    np.savez_compressed(
        output_path,
        shape_ids=np.asarray(shape_ids, dtype=str),
        planes=flat_p,
        p99=flat_s,
        offsets=offsets,
        thresholds=np.asarray(thresholds, dtype=np.float32),
        latencies_s=np.asarray(latencies, dtype=np.float32),
        meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    return output_path


def load_raw_candidates(path: Path) -> tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        shape_ids = [str(s) for s in z["shape_ids"].tolist()]
        planes = np.asarray(z["planes"], dtype=np.float32)
        p99 = np.asarray(z["p99"], dtype=np.float32)
        offsets = np.asarray(z["offsets"], dtype=np.int64)
        meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z.files else {}
    by_id = {
        sid: (planes[offsets[i] : offsets[i + 1]], p99[offsets[i] : offsets[i + 1]])
        for i, sid in enumerate(shape_ids)
    }
    return shape_ids, by_id, meta


def filter_by_p99(planes: np.ndarray, p99: np.ndarray, threshold: float) -> np.ndarray:
    if len(planes) == 0:
        return np.empty((0, 7), dtype=np.float32)
    mask = np.asarray(p99, dtype=np.float64) <= threshold
    return np.asarray(planes[mask], dtype=np.float32).reshape(-1, 7)


def _select_shape_ids(h5_path: Path, max_shapes: int | None, subset_seed: int) -> list[str]:
    with h5py.File(h5_path, "r") as fh:
        ids = sorted(fh.keys())
    if max_shapes is not None and max_shapes < len(ids):
        idx = np.sort(np.random.default_rng(subset_seed).choice(len(ids), max_shapes, replace=False))
        ids = [ids[int(i)] for i in idx]
    return ids


def _init_fast_worker(upstream_dir: str, variant: str, fast_seed: int, cpu_only: bool) -> None:
    global _WORKER_MODS, _WORKER_VARIANT, _WORKER_FAST_SEED
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _WORKER_MODS, _ = load_upstream_fast(Path(upstream_dir))
    _WORKER_VARIANT = variant
    _WORKER_FAST_SEED = fast_seed


def _fast_worker(task: tuple[str, np.ndarray]):
    sid, pts = task
    assert _WORKER_MODS is not None
    acc, cand, p99, thr, dt = detect_shape_fast(pts, _WORKER_MODS, variant=_WORKER_VARIANT, fast_seed=_WORKER_FAST_SEED)
    return sid, acc, cand, p99, thr, dt


def cmd_run(args: argparse.Namespace) -> int:
    ds = args.dataset.expanduser().resolve()
    refuse_train_split(ds)
    if args.cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["JAX_PLATFORMS"] = "cpu"
    mods, commit = load_upstream_fast(args.upstream_dir)
    if args.expected_commit and commit != args.expected_commit:
        raise ValueError(f"Upstream FAST commit is {commit!r}, expected {args.expected_commit!r}")

    shape_ids = _select_shape_ids(ds, args.max_shapes, args.subset_seed)
    tasks: list[tuple[str, np.ndarray]] = []
    min_unique_ratio = 1.0
    with h5py.File(ds, "r") as fh:
        for sid in shape_ids:
            pts = np.asarray(fh[sid]["points"], dtype=np.float32)
            uniq_ratio = len(np.unique(pts, axis=0)) / max(1, len(pts))
            min_unique_ratio = min(min_unique_ratio, uniq_ratio)
            tasks.append((sid, pts))

    t0 = time.perf_counter()
    if args.workers <= 1:
        results = [
            (sid, *detect_shape_fast(pts, mods, variant=args.variant, fast_seed=args.fast_seed))
            for sid, pts in tasks
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_fast_worker,
            initargs=(str(args.upstream_dir.resolve()), args.variant, args.fast_seed, args.cpu_only),
        ) as pool:
            results = list(pool.map(_fast_worker, tasks, chunksize=8))
    wall_s = time.perf_counter() - t0

    out_dir = args.output_dir.expanduser().resolve()
    meta = {
        "method": f"fast_{args.variant}",
        "upstream_commit": commit,
        "fast_seed": args.fast_seed,
        "dataset_path": str(ds),
        "split": infer_split(ds),
        "num_shapes": len(shape_ids),
        "min_unique_point_ratio": round(min_unique_ratio, 6),
        "cpu_only": bool(args.cpu_only),
        "wall_s": round(wall_s, 3),
        "median_shape_s": round(float(np.median([r[5] for r in results])), 4) if results else 0.0,
    }
    npz_path = save_predictions_npz(
        out_dir / "predictions.npz",
        [r[0] for r in results],
        [r[1] for r in results],
        postprocess_params={"mode": f"fast_{args.variant}", "upstream_commit": commit, "fast_seed": args.fast_seed},
    )
    raw_path = save_raw_candidates(
        out_dir / "raw_candidates.npz",
        [r[0] for r in results],
        [r[2] for r in results],
        [r[3] for r in results],
        [r[4] for r in results],
        [r[5] for r in results],
        meta,
    )
    (out_dir / "fast_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"FAST ({args.variant}, {commit[:8]}) on {len(results)} shapes -> {npz_path} & {raw_path} in {wall_s:.1f}s")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    ds = args.dataset.expanduser().resolve()
    require_valid_split(ds)
    core = _load_metrics_core()

    raw_path = args.raw_candidates.expanduser().resolve()
    shape_ids, by_id, raw_meta = load_raw_candidates(raw_path)
    excluded = set(args.exclude_categories)
    shapes: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    with h5py.File(ds, "r") as fh:
        for sid in shape_ids:
            cat, _ = core.parse_shape_metadata(sid)
            if cat in excluded:
                continue
            g = fh[sid]
            pts = np.asarray(g["points"], dtype=np.float64)
            gt = np.asarray(g["planar_symmetries"], dtype=np.float64) if "planar_symmetries" in g else np.empty((0, 6))
            gt = np.empty((0, 6), dtype=np.float64) if gt.dtype.kind != "f" or gt.size == 0 else gt.reshape(-1, 6)
            shapes.append((sid, cat, pts, gt))

    sweep: list[dict[str, Any]] = []
    for thr in DEFAULT_P99_THRESHOLDS:
        aps = []
        exacts = []
        tp_sum = fp_sum = fn_sum = 0
        for sid, cat, pts, gt in shapes:
            pl, p99 = by_id[sid]
            pred = filter_by_p99(pl, p99, thr)
            rec = core.evaluate_shape(
                pts,
                pred,
                gt,
                shape_id=sid,
                category=cat,
                angle_threshold_deg=args.angle_threshold,
                epsilon_rate=args.epsilon_rate,
                eval_conf_threshold=None,
                matching_mode="closest",
            )
            aps.append(rec.ap_standard)
            exacts.append(1.0 if rec.exact_match else 0.0)
            tp_sum += rec.tp
            fp_sum += rec.fp
            fn_sum += rec.fn
        prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
        rec_m = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
        f1 = 2.0 * prec * rec_m / (prec + rec_m) if (prec + rec_m) > 0 else 0.0
        sweep.append(
            {
                "p99_threshold": float(thr),
                "filtered_count": len(shapes),
                "filtered_mAP_standard": round(float(np.mean(aps)), 6) if aps else 0.0,
                "filtered_micro_f1": round(f1, 6),
                "filtered_micro_precision": round(prec, 6),
                "filtered_micro_recall": round(rec_m, 6),
                "filtered_exact_match_rate": round(float(np.mean(exacts)), 6) if exacts else 0.0,
                "filtered_fp_per_shape": round(fp_sum / max(1, len(shapes)), 6),
            }
        )

    best_map = max(sweep, key=lambda r: (r["filtered_mAP_standard"], r["filtered_micro_f1"]))
    best_f1 = max(sweep, key=lambda r: (r["filtered_micro_f1"], r["filtered_mAP_standard"]))
    payload = {
        "schema_version": "1.0",
        "mode": "fast_valid_cal",
        "calibration_dataset": str(ds),
        "calibration_split": "valid",
        "angle_threshold_deg": args.angle_threshold,
        "epsilon_rate": args.epsilon_rate,
        "exclude_categories": list(args.exclude_categories),
        "raw_candidates_path": str(raw_path),
        "raw_candidates_sha256": file_sha256(raw_path),
        "raw_meta": raw_meta,
        "operating_points": {
            "best_map": {"p99_threshold": best_map["p99_threshold"], "valid_metrics": best_map},
            "best_f1": {"p99_threshold": best_f1["p99_threshold"], "valid_metrics": best_f1},
        },
        "sweep": sweep,
    }
    out_json = args.output_json.expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"FAST frozen on valid ({len(shapes)} shapes): best_map={best_map['p99_threshold']} (mAP={best_map['filtered_mAP_standard']}) | best_f1={best_f1['p99_threshold']} (F1={best_f1['filtered_micro_f1']})")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    frozen_path = args.frozen_json.expanduser().resolve()
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen.get("calibration_split") != "valid":
        raise ValueError(f"Refusing frozen FAST config not calibrated on valid split: {frozen_path}")
    thr = float(frozen["operating_points"][args.operating_point]["p99_threshold"])

    raw_path = args.raw_candidates.expanduser().resolve()
    shape_ids, by_id, raw_meta = load_raw_candidates(raw_path)
    planes_list = [filter_by_p99(*by_id[sid], thr) for sid in shape_ids]
    out_path = args.output.expanduser().resolve()
    save_predictions_npz(
        out_path,
        shape_ids,
        planes_list,
        postprocess_params={
            "mode": f"fast_valid_cal_{args.operating_point}",
            "p99_threshold": thr,
            "frozen_json_sha256": file_sha256(frozen_path),
            "upstream_commit": raw_meta.get("upstream_commit"),
            "calibration_split": "valid",
        },
    )
    print(f"Wrote {out_path} ({len(shape_ids)} shapes, p99 <= {thr})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("run", help="Run FAST native or adapted_sparse on an HDF5 split.")
    p1.add_argument("--dataset", type=Path, required=True)
    p1.add_argument("--upstream-dir", type=Path, required=True)
    p1.add_argument("--variant", choices=("native", "adapted_sparse"), required=True)
    p1.add_argument("--output-dir", type=Path, required=True)
    p1.add_argument("--fast-seed", type=int, default=20260929)
    p1.add_argument("--expected-commit", type=str, default=None)
    p1.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p1.add_argument("--cpu-only", action="store_true", help="Force JAX_PLATFORMS=cpu.")
    p1.add_argument("--max-shapes", type=int, default=None)
    p1.add_argument("--subset-seed", type=int, default=0)
    p1.set_defaults(func=cmd_run)

    p2 = sub.add_parser("calibrate", help="Freeze scalar p99 cutoff strictly on valid.h5.")
    p2.add_argument("--dataset", type=Path, required=True)
    p2.add_argument("--raw-candidates", type=Path, required=True)
    p2.add_argument("--output-json", type=Path, required=True)
    p2.add_argument("--angle-threshold", type=float, default=1.0)
    p2.add_argument("--epsilon-rate", type=float, default=0.01)
    p2.add_argument("--exclude-categories", nargs="*", default=["cylinder", "revolution"])
    p2.set_defaults(func=cmd_calibrate)

    p3 = sub.add_parser("apply", help="Apply frozen valid.h5 p99 cutoff to emit predictions.npz.")
    p3.add_argument("--frozen-json", type=Path, required=True)
    p3.add_argument("--operating-point", choices=("best_map", "best_f1"), required=True)
    p3.add_argument("--raw-candidates", type=Path, required=True)
    p3.add_argument("--output", type=Path, required=True)
    p3.set_defaults(func=cmd_apply)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
