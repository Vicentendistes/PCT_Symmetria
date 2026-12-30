"""SO(3) rotation consistency evaluator (I-12) for 3D reflection symmetry plane detectors.

Evaluates empirical SO(3) equivariance on a deterministic stratified subset of shapes
(default: N = 1,000 filtered shapes from Symmetria-Hard-100k test.h5) across R = 8 fixed
Haar-uniform SO(3) rotations (with r = 0 fixed as the identity I_3).

For each shape X and rotation R_r in SO(3):
  1. Rotate point cloud in float64: X^(r) = X @ R_r^T (matching gpu_random_rotation).
  2. Run strict FP32 inference (TF32 disabled) and the model's frozen post-processing
     (DBSCAN+mean ms=1 for global/query heads; DBSCAN+mean ms=10 for dense heads).
  3. Derotate predicted planes back to the canonical frame:
        n_canon = n_rot @ R_r   (column form: R_r^T n_rot)
        c_canon = c_rot @ R_r   (column form: R_r^T c_rot)
  4. Report three clearly separated axes:
     (1) Pure rotational stability (Hungarian 1-to-1 antipodal angular matching between
         rotations, both vs identity r=0 and across all C(R,2) rotation pairs, plus
         count consistency and set-level F1 so empty/dropped predictions cannot hide).
     (2) Accuracy vs canonical GT under rotation (official mAP_Std, F1, Precision, Recall,
         Exact Match, FP/shape at 1 deg and 3 deg: per rotation and mean +/- std across R).
     (3) Predicted count K stability broken down by GT order m = k_gt (for ORD29 analysis).

Supports ``--save-predictions`` (compact ~0.7 MB ``derotated_predictions.npz``) and
``--from-predictions`` for 100% independent CPU-only re-scoring parity verification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.metrics.core import (
    DEFAULT_EXCLUDED_CATEGORIES,
    K_BUCKETS,
    ShapeEvalRecord,
    aggregate_results,
    compute_bbox_diagonal,
    evaluate_shape,
    parse_shape_metadata,
    safe_normalize_normals,
)
from src.metrics.evaluate import get_git_info, infer_dataset_name, parse_workers
from src.metrics.postprocess import (
    PostprocessConfig,
    VALID_CLUSTER_REPS,
    VALID_DBSCAN_BACKENDS,
    VALID_POSTPROCESS_MODES,
    consolidate_candidates_dbscan,
    consolidate_candidates_none,
    consolidate_candidates_slot_agg_nms,
    init_cpu_worker,
)
from src.metrics.provenance import infer_split

DEFAULT_NUM_SHAPES = 1000
DEFAULT_NUM_ROTATIONS = 8
DEFAULT_SUBSET_SEED = 20261230
DEFAULT_ROTATION_SEED = 20261230
DEFAULT_EPSILON_RATE = 0.01
DEFAULT_ANGLE_THRESHOLDS: tuple[float, ...] = (1.0, 3.0)


def refuse_train_split(dataset_path: Path) -> None:
    """Block evaluation on training splits (audit M-10)."""
    if infer_split(dataset_path) == "train":
        raise ValueError(
            f"Refusing to run rotation consistency evaluation on training split: {dataset_path}"
        )


def refuse_foreign_output(
    output_dir: Path,
    dataset_path: Path,
    checkpoint_sha256: str | None,
    *,
    overwrite: bool = False,
) -> None:
    """Prevent accidental clobbering of another run/dataset in output_dir (audit A-4)."""
    if overwrite:
        return
    summary_path = output_dir / "summary.json"
    if not summary_path.is_file():
        return
    try:
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        prev_tr = prev.get("traceability") or {}
        old_name = str(prev_tr.get("dataset_name", ""))
        old_path = str(prev_tr.get("dataset_path", ""))
        old_sha = prev_tr.get("checkpoint_sha256")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return
    new_name = infer_dataset_name(dataset_path)
    same_dataset = (new_name == old_name) and (infer_split(old_path) == infer_split(dataset_path))
    same_ckpt = (checkpoint_sha256 is None) or (old_sha is None) or (old_sha == checkpoint_sha256)
    if not same_dataset or not same_ckpt:
        raise FileExistsError(
            f"{output_dir} already holds a rotation consistency summary for "
            f"dataset={old_name!r}, ckpt={str(old_sha)[:12]!r}; refusing to overwrite. "
            "Pass --output-dir <new_dir> or --overwrite."
        )


def compute_file_sha256(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_shape_ids_sha256(shape_ids: Sequence[str]) -> str:
    payload = ("\n".join(str(s) for s in shape_ids) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_so3_rotations(num_rotations: int = 8, seed: int = DEFAULT_ROTATION_SEED) -> np.ndarray:
    """Generate deterministic Haar-uniform SO(3) matrices (R, 3, 3) float64 with R[0] = I_3.

    Uses normalized Gaussian quaternions (exact Haar measure on SO(3)) via NumPy's
    PCG64 Generator for cross-platform determinism.
    """
    if num_rotations < 2:
        raise ValueError(f"num_rotations must be >= 2 (identity + >=1 rotation), got {num_rotations}")

    rng = np.random.default_rng(int(seed))
    rots = np.empty((num_rotations, 3, 3), dtype=np.float64)
    rots[0] = np.eye(3, dtype=np.float64)

    for idx in range(1, num_rotations):
        while True:
            q = rng.standard_normal(4)
            norm = float(np.linalg.norm(q))
            if norm > 1e-8:
                q = q / norm
                break
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        R = np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        # Validate exact orthogonality and proper orientation det(R) = +1.
        if abs(float(np.linalg.det(R)) - 1.0) > 1e-9 or float(np.max(np.abs(R.T @ R - np.eye(3)))) > 1e-9:
            raise RuntimeError(f"Generated matrix {idx} is not a valid SO(3) rotation.")
        rots[idx] = R

    return rots


def rotate_points(points: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Apply proper rotation R in SO(3) to row-vector point cloud (N, 3): X_rot = X @ R^T."""
    pts = np.asarray(points, dtype=np.float64)
    R64 = np.asarray(R, dtype=np.float64)
    if np.array_equal(R64, np.eye(3, dtype=np.float64)):
        return np.asarray(points, dtype=np.float32).copy()
    return (pts @ R64.T).astype(np.float32)


def derotate_planes(planes: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Map predicted planes (P, 7) from rotated frame back to canonical frame.

    In column-vector notation: n_canon = R^T n_rot, c_canon = R^T c_rot.
    In row-vector notation:    n_canon = n_rot @ R, c_canon = c_rot @ R.
    Normals are safely unit-normalized in float64 before casting to float32.
    """
    arr = np.asarray(planes, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 7), dtype=np.float32)
    arr = arr.reshape(-1, 7)
    R64 = np.asarray(R, dtype=np.float64)

    out = np.empty_like(arr, dtype=np.float32)
    n_canon = safe_normalize_normals(arr[:, 0:3].astype(np.float64) @ R64)
    c_canon = arr[:, 3:6].astype(np.float64) @ R64
    out[:, 0:3] = n_canon.astype(np.float32)
    out[:, 3:6] = c_canon.astype(np.float32)
    out[:, 6] = arr[:, 6]
    return out


def select_stratified_subset(
    dataset_path: Path,
    *,
    num_shapes: int = DEFAULT_NUM_SHAPES,
    seed: int = DEFAULT_SUBSET_SEED,
    exclude_categories: Sequence[str] = DEFAULT_EXCLUDED_CATEGORIES,
) -> list[str]:
    """Deterministically select ``num_shapes`` shapes stratified by ``(category, k_gt)``.

    Excludes ``exclude_categories`` before sampling so every sampled shape has well-defined
    finite discrete symmetry planes. Uses largest-remainder proportional allocation with a
    floor of 1 per non-empty stratum (when ``num_shapes >= num_strata``). Returns sorted
    ``shape_ids`` for deterministic batching.
    """
    excluded = {c.strip().casefold() for c in exclude_categories if c and c.strip()}
    strata: dict[tuple[str, int], list[str]] = defaultdict(list)

    with h5py.File(str(dataset_path), "r") as h5f:
        for sid in sorted(h5f.keys()):
            cat, _ = parse_shape_metadata(sid)
            if cat.casefold() in excluded:
                continue
            grp = h5f[sid]
            k_gt = int(grp["planar_symmetries"].shape[0]) if "planar_symmetries" in grp else 0
            strata[(cat, k_gt)].append(sid)

    all_eligible = sorted(sid for members in strata.values() for sid in members)
    if num_shapes <= 0 or num_shapes >= len(all_eligible):
        return all_eligible

    keys = sorted(strata.keys())
    total = len(all_eligible)
    rng = np.random.default_rng(int(seed))

    # Proportional allocation with largest-remainder rounding (and min 1 per stratum if feasible).
    alloc: dict[tuple[str, int], int] = {}
    if num_shapes >= len(keys):
        # Guarantee at least 1 per stratum, distribute remaining proportionally to excess capacity.
        base = {k: 1 for k in keys}
        remaining = num_shapes - len(keys)
        capacities = {k: len(strata[k]) - 1 for k in keys}
        cap_sum = sum(capacities.values())
        if remaining > 0 and cap_sum > 0:
            raw = {k: remaining * (capacities[k] / cap_sum) for k in keys}
            add = {k: min(capacities[k], int(math.floor(raw[k]))) for k in keys}
            leftover = remaining - sum(add.values())
            order = sorted(
                keys,
                key=lambda k: (-(raw[k] - math.floor(raw[k])), -capacities[k], k),
            )
            for k in order:
                if leftover <= 0:
                    break
                if add[k] < capacities[k]:
                    add[k] += 1
                    leftover -= 1
            alloc = {k: base[k] + add[k] for k in keys}
        else:
            alloc = base
    else:
        raw = {k: num_shapes * (len(strata[k]) / total) for k in keys}
        alloc = {k: int(math.floor(raw[k])) for k in keys}
        leftover = num_shapes - sum(alloc.values())
        order = sorted(keys, key=lambda k: (-(raw[k] - math.floor(raw[k])), -len(strata[k]), k))
        for k in order[:leftover]:
            alloc[k] += 1

    selected: list[str] = []
    for k in keys:
        members = strata[k]
        take = alloc[k]
        if take <= 0:
            continue
        if take >= len(members):
            selected.extend(members)
        else:
            idx = rng.choice(len(members), size=take, replace=False)
            selected.extend(members[int(i)] for i in idx)

    selected.sort()
    if len(selected) != num_shapes:
        raise RuntimeError(f"Stratified subset expected {num_shapes} shapes, got {len(selected)}")
    return selected


def match_plane_sets_hungarian(
    planes_a: np.ndarray,
    planes_b: np.ndarray,
    *,
    bbox_diag: float,
    epsilon_rate: float = DEFAULT_EPSILON_RATE,
) -> dict[str, Any]:
    """Optimal 1-to-1 Hungarian matching between two derotated plane sets in canonical frame.

    Cost matrix is antipodal-invariant angular distance in degrees:
        theta(a, b) = arccos(clip(|n_a . n_b|, 0, 1)) in [0, 90].

    Also evaluates symmetric normalized plane offset distance d_rel for every matched pair
    and tracks unmatched planes explicitly for set-level consistency F1.
    """
    a = np.asarray(planes_a, dtype=np.float64).reshape(-1, 7) if np.asarray(planes_a).size else np.empty((0, 7), dtype=np.float64)
    b = np.asarray(planes_b, dtype=np.float64).reshape(-1, 7) if np.asarray(planes_b).size else np.empty((0, 7), dtype=np.float64)
    p, q = int(a.shape[0]), int(b.shape[0])

    if p == 0 or q == 0:
        return {
            "count_a": p,
            "count_b": q,
            "matched_count": 0,
            "exact_count_match": (p == q),
            "abs_count_diff": abs(p - q),
            "both_empty": (p == 0 and q == 0),
            "one_empty": ((p == 0) != (q == 0)),
            "angles_deg": np.empty((0,), dtype=np.float64),
            "dist_rel": np.empty((0,), dtype=np.float64),
            "tp_ang_1deg": 0,
            "tp_ang_2deg": 0,
            "tp_geom_1deg": 0,
            "tp_geom_2deg": 0,
        }

    na = safe_normalize_normals(a[:, 0:3])
    nb = safe_normalize_normals(b[:, 0:3])
    ca = a[:, 3:6]
    cb = b[:, 3:6]

    # Antipodal-invariant cosine similarity -> angle in degrees [0, 90].
    dots = np.abs(na @ nb.T)
    np.clip(dots, 0.0, 1.0, out=dots)
    angle_mat = np.degrees(np.arccos(dots))

    # Any degenerate zero-norm normal gets penalty 90 deg so it never falsely matches.
    valid_a = np.linalg.norm(na, axis=1) > 1e-8
    valid_b = np.linalg.norm(nb, axis=1) > 1e-8
    if not np.all(valid_a):
        angle_mat[~valid_a, :] = 90.0
    if not np.all(valid_b):
        angle_mat[:, ~valid_b] = 90.0

    row_ind, col_ind = linear_sum_assignment(angle_mat)
    matched_angles = angle_mat[row_ind, col_ind]

    # Symmetric point-to-plane offset distance normalized by canonical bbox diagonal.
    diff_c = cb[col_ind] - ca[row_ind]  # (k, 3)
    d_ab = np.abs(np.sum(na[row_ind] * diff_c, axis=1))
    d_ba = np.abs(np.sum(nb[col_ind] * (-diff_c), axis=1))
    d_sym = 0.5 * (d_ab + d_ba)
    if bbox_diag > 1e-12:
        matched_d_rel = d_sym / float(bbox_diag)
    else:
        matched_d_rel = np.zeros_like(d_sym)

    ang_lt_1 = matched_angles < 1.0
    ang_lt_2 = matched_angles < 2.0
    dist_ok = matched_d_rel < float(epsilon_rate)

    return {
        "count_a": p,
        "count_b": q,
        "matched_count": int(matched_angles.shape[0]),
        "exact_count_match": (p == q),
        "abs_count_diff": abs(p - q),
        "both_empty": False,
        "one_empty": False,
        "angles_deg": matched_angles,
        "dist_rel": matched_d_rel,
        "tp_ang_1deg": int(np.sum(ang_lt_1)),
        "tp_ang_2deg": int(np.sum(ang_lt_2)),
        "tp_geom_1deg": int(np.sum(ang_lt_1 & dist_ok)),
        "tp_geom_2deg": int(np.sum(ang_lt_2 & dist_ok)),
    }


def _summarize_pair_comparisons(
    pair_results: list[dict[str, Any]],
    shape_medians: list[float],
    epsilon_rate: float,
) -> dict[str, Any]:
    """Aggregate a list of Hungarian pair comparison dicts into summary statistics."""
    n_pairs = len(pair_results)
    if n_pairs == 0:
        return {"num_pairs": 0}

    angles_all = (
        np.concatenate([r["angles_deg"] for r in pair_results if r["matched_count"] > 0])
        if any(r["matched_count"] > 0 for r in pair_results)
        else np.empty((0,), dtype=np.float64)
    )
    drel_all = (
        np.concatenate([r["dist_rel"] for r in pair_results if r["matched_count"] > 0])
        if any(r["matched_count"] > 0 for r in pair_results)
        else np.empty((0,), dtype=np.float64)
    )

    total_planes_both = sum(r["count_a"] + r["count_b"] for r in pair_results)
    tp_ang_1 = sum(r["tp_ang_1deg"] for r in pair_results)
    tp_ang_2 = sum(r["tp_ang_2deg"] for r in pair_results)
    tp_geom_1 = sum(r["tp_geom_1deg"] for r in pair_results)
    tp_geom_2 = sum(r["tp_geom_2deg"] for r in pair_results)

    n_matched = int(angles_all.shape[0])
    both_empty = sum(1 for r in pair_results if r["both_empty"])
    one_empty = sum(1 for r in pair_results if r["one_empty"])
    exact_k = sum(1 for r in pair_results if r["exact_count_match"])
    mean_abs_k_diff = float(np.mean([r["abs_count_diff"] for r in pair_results]))

    def _safe_q(arr: np.ndarray, q: float) -> float | None:
        return float(np.quantile(arr, q)) if arr.size > 0 else None

    def _safe_pct(arr: np.ndarray, thr: float) -> float | None:
        return float(100.0 * np.mean(arr < thr)) if arr.size > 0 else None

    def _f1(tp: int, denom: int) -> float | None:
        return float(2.0 * tp / denom) if denom > 0 else None

    shape_med_arr = np.asarray(shape_medians, dtype=np.float64)

    return {
        "num_pairs": n_pairs,
        "num_matched_plane_pairs": n_matched,
        "both_empty_pairs": both_empty,
        "one_empty_pairs": one_empty,
        "matched_pair_coverage_rate": float(sum(1 for r in pair_results if r["matched_count"] > 0) / n_pairs),
        "exact_count_match_rate": float(exact_k / n_pairs),
        "mean_abs_count_diff": mean_abs_k_diff,
        "median_deg": _safe_q(angles_all, 0.5),
        "mean_deg": float(np.mean(angles_all)) if n_matched > 0 else None,
        "p25_deg": _safe_q(angles_all, 0.25),
        "p75_deg": _safe_q(angles_all, 0.75),
        "p90_deg": _safe_q(angles_all, 0.90),
        "pct_lt_1deg": _safe_pct(angles_all, 1.0),
        "pct_lt_2deg": _safe_pct(angles_all, 2.0),
        "pct_lt_5deg": _safe_pct(angles_all, 5.0),
        "shape_median_deg_median": _safe_q(shape_med_arr, 0.5),
        "shape_median_deg_mean": float(np.mean(shape_med_arr)) if shape_med_arr.size > 0 else None,
        "num_shapes_with_matched_pairs": int(shape_med_arr.size),
        "median_dist_rel": _safe_q(drel_all, 0.5),
        "pct_dist_rel_lt_eps": _safe_pct(drel_all, float(epsilon_rate)),
        "micro_set_f1_ang_1deg": _f1(tp_ang_1, total_planes_both),
        "micro_set_f1_ang_2deg": _f1(tp_ang_2, total_planes_both),
        "micro_set_f1_geom_1deg": _f1(tp_geom_1, total_planes_both),
        "micro_set_f1_geom_2deg": _f1(tp_geom_2, total_planes_both),
    }


def _consolidate_single_shape(payload: tuple[Any, ...]) -> np.ndarray:
    """Worker-safe postprocessing for one shape's confidence-filtered candidates."""
    valid_normals, valid_confs, valid_centers, valid_slots, post_kwargs = payload
    mode = post_kwargs["mode"]
    if mode == "dbscan":
        return consolidate_candidates_dbscan(
            valid_normals,
            valid_confs,
            valid_centers,
            eps=post_kwargs["dbscan_eps"],
            min_samples=post_kwargs["dbscan_min_samples"],
            cluster_rep=post_kwargs["cluster_rep"],
            dbscan_backend=post_kwargs.get("dbscan_backend", "veronese_ball_tree"),
            normalize_normals=post_kwargs["normalize_normals_before_dbscan"],
        )
    if mode == "slot_agg_nms":
        if valid_slots is None:
            raise ValueError("slot_agg_nms requires valid_slots")
        return consolidate_candidates_slot_agg_nms(
            valid_normals,
            valid_confs,
            valid_centers,
            valid_slots,
            min_votes=post_kwargs["dbscan_min_samples"],
            nms_eps=post_kwargs["dbscan_eps"],
            cluster_rep=post_kwargs["cluster_rep"],
            normalize_normals=post_kwargs["normalize_normals_before_dbscan"],
        )
    return consolidate_candidates_none(valid_normals, valid_confs, valid_centers)


def _consolidate_chunk(chunk: list[tuple[Any, ...]]) -> list[np.ndarray]:
    return [_consolidate_single_shape(item) for item in chunk]


def save_derotated_predictions_npz(
    output_path: Path,
    *,
    shape_ids: Sequence[str],
    rotations_so3: np.ndarray,
    derotated_planes: list[list[np.ndarray]],
    meta: dict[str, Any],
) -> Path:
    """Save compact CSR .npz storing derotated planes for all (shape_idx, rot_idx) pairs.

    Flat slot index = shape_idx * num_rotations + rot_idx.
    """
    n_shapes = len(shape_ids)
    n_rots = int(rotations_so3.shape[0])
    offsets = np.zeros(n_shapes * n_rots + 1, dtype=np.int64)
    chunks: list[np.ndarray] = []
    cursor = 0
    for s_idx in range(n_shapes):
        for r_idx in range(n_rots):
            arr = np.asarray(derotated_planes[s_idx][r_idx], dtype=np.float32)
            arr = arr.reshape(-1, 7) if arr.size else np.empty((0, 7), dtype=np.float32)
            chunks.append(arr)
            cursor += arr.shape[0]
            offsets[s_idx * n_rots + r_idx + 1] = cursor

    stacked = np.concatenate(chunks, axis=0) if cursor > 0 else np.empty((0, 7), dtype=np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        shape_ids=np.asarray(shape_ids, dtype=str),
        rotations_so3=np.asarray(rotations_so3, dtype=np.float64),
        planes=stacked,
        offsets=offsets,
        meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    return output_path


def load_derotated_predictions_npz(
    npz_path: Path,
) -> tuple[list[str], np.ndarray, list[list[np.ndarray]], dict[str, Any]]:
    """Load saved derotated predictions produced by ``save_derotated_predictions_npz``."""
    with np.load(npz_path, allow_pickle=False) as data:
        required = {"shape_ids", "rotations_so3", "planes", "offsets"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Invalid derotated_predictions.npz {npz_path}; missing keys {sorted(missing)}")
        shape_ids = [str(s) for s in data["shape_ids"].tolist()]
        rotations_so3 = np.asarray(data["rotations_so3"], dtype=np.float64)
        planes = np.asarray(data["planes"], dtype=np.float32)
        offsets = np.asarray(data["offsets"], dtype=np.int64)
        meta = json.loads(str(data["meta_json"])) if "meta_json" in data.files else {}

    n_shapes = len(shape_ids)
    n_rots = int(rotations_so3.shape[0])
    if len(offsets) != n_shapes * n_rots + 1:
        raise ValueError(f"Expected offsets length {n_shapes * n_rots + 1}, got {len(offsets)}")
    planes = planes.reshape(-1, 7) if planes.size else np.empty((0, 7), dtype=np.float32)

    out: list[list[np.ndarray]] = []
    for s_idx in range(n_shapes):
        per_rot: list[np.ndarray] = []
        for r_idx in range(n_rots):
            slot = s_idx * n_rots + r_idx
            st, en = int(offsets[slot]), int(offsets[slot + 1])
            per_rot.append(planes[st:en].copy())
        out.append(per_rot)
    return shape_ids, rotations_so3, out, meta


def run_model_on_rotations(
    checkpoint_path: Path,
    dataset_path: Path,
    shape_ids: list[str],
    rotations_so3: np.ndarray,
    *,
    post_config: PostprocessConfig,
    device_str: str = "auto",
    batch_size: int = 64,
    workers: int = 0,
    amp_mode: str = "none",
    allow_tf32: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run strict FP32 batched inference + frozen postprocess across all R rotations.

    Returns derotated canonical-frame planes ``derotated_planes[s_idx][r_idx]`` plus
    runtime/model telemetry.
    """
    import torch
    from contextlib import nullcontext
    from src.metrics.adapters import (
        _cuda_sync,
        _stack_point_batches,
        _to_json_safe,
        inspect_checkpoint_metadata,
        iter_h5_batches,
        resolve_device,
    )
    from src.model.LightningSymmetryModel import LightningSymmetryModel
    from src.utils.traceability import detect_gpu_name

    model_type, head_type = inspect_checkpoint_metadata(checkpoint_path)
    if model_type != "dense":
        raise ValueError(
            f"Unsupported model_type={model_type!r} for rotation consistency (expected 'dense' LightningSymmetryModel)."
        )

    device = resolve_device(device_str)
    gpu_name = None
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device) or detect_gpu_name(device.index or 0)
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp_mode)
    if amp_mode not in ("none", "fp16", "bf16"):
        raise ValueError(f"Unsupported amp_mode={amp_mode!r}; use 'none', 'fp16', or 'bf16'.")

    model = LightningSymmetryModel.load_from_checkpoint(str(checkpoint_path), map_location="cpu")
    model.eval()
    model = model.to(device)

    hparams = _to_json_safe(dict(model.hparams))
    num_params_total = sum(p.numel() for p in model.parameters())
    post_kwargs = post_config.to_dict()
    conf_thresh = float(post_config.conf_threshold)
    need_slots = post_config.mode == "slot_agg_nms"

    n_shapes = len(shape_ids)
    n_rots = int(rotations_so3.shape[0])
    derotated_planes: list[list[np.ndarray]] = [
        [np.empty((0, 7), dtype=np.float32) for _ in range(n_rots)] for _ in range(n_shapes)
    ]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    io_s = 0.0
    forward_s = 0.0
    post_s = 0.0
    t_wall0 = time.perf_counter()

    effective_workers = workers if (workers > 0 and n_shapes >= 16) else 0
    executor: ProcessPoolExecutor | None = (
        ProcessPoolExecutor(max_workers=effective_workers, initializer=init_cpu_worker)
        if effective_workers > 0
        else None
    )

    try:
        with h5py.File(str(dataset_path), "r") as h5f:
            num_batches = math.ceil(n_shapes / batch_size) if n_shapes else 0
            iterator = iter_h5_batches(h5f, shape_ids, batch_size)
            if show_progress:
                iterator = tqdm(iterator, total=num_batches, desc="Rotation consistency inference")

            cursor = 0
            with torch.inference_mode():
                for batch_ids, _cats, _perts, pts_list, _gt_list, b_io_s in iterator:
                    io_s += b_io_s
                    b_size = len(batch_ids)

                    for r_idx in range(n_rots):
                        R = rotations_so3[r_idx]
                        rot_pts_list = [rotate_points(pts, R) for pts in pts_list]
                        batch_cands: list[Any] = [None] * b_size

                        for indices, pts_np_batch in _stack_point_batches(rot_pts_list):
                            pts_t = torch.from_numpy(pts_np_batch).permute(0, 2, 1).contiguous()
                            if device.type == "cuda":
                                pts_t = pts_t.pin_memory().to(device, non_blocking=True)
                            else:
                                pts_t = pts_t.to(device)

                            amp_ctx = (
                                torch.autocast(device_type="cuda", dtype=amp_dtype)
                                if (device.type == "cuda" and amp_dtype is not None)
                                else nullcontext()
                            )
                            _cuda_sync(device)
                            t0 = time.perf_counter()
                            with amp_ctx:
                                pred_n, pred_c, pred_cent = model(pts_t)
                            _cuda_sync(device)
                            forward_s += time.perf_counter() - t0

                            m_slots = int(pred_n.shape[2])
                            for local_b, orig_b in enumerate(indices):
                                c_flat = pred_c[local_b].reshape(-1)
                                valid_idx = torch.nonzero(c_flat > conf_thresh, as_tuple=False).squeeze(1)
                                n_valid = int(valid_idx.numel())
                                if n_valid == 0:
                                    v_norm = np.empty((0, 3), dtype=np.float32)
                                    v_conf = np.empty((0,), dtype=np.float32)
                                    v_cent = np.empty((0, 3), dtype=np.float32)
                                    v_slots = np.empty((0,), dtype=np.int32) if need_slots else None
                                else:
                                    n_flat = pred_n[local_b].reshape(-1, 3)
                                    point_idx = torch.div(valid_idx, m_slots, rounding_mode="floor")
                                    v_norm = n_flat[valid_idx].to(torch.float32).cpu().numpy()
                                    v_conf = c_flat[valid_idx].to(torch.float32).cpu().numpy()
                                    v_cent = pred_cent[local_b, point_idx].to(torch.float32).cpu().numpy()
                                    v_slots = (
                                        torch.remainder(valid_idx, m_slots).to(torch.int32).cpu().numpy()
                                        if need_slots
                                        else None
                                    )
                                batch_cands[orig_b] = (v_norm, v_conf, v_cent, v_slots, post_kwargs)

                        t_post0 = time.perf_counter()
                        if executor is None:
                            planes_rot = [_consolidate_single_shape(p) for p in batch_cands]
                        else:
                            chunk_size = max(1, math.ceil(b_size / effective_workers))
                            chunks = [batch_cands[i : i + chunk_size] for i in range(0, b_size, chunk_size)]
                            planes_rot = [
                                item
                                for sub in executor.map(_consolidate_chunk, chunks)
                                for item in sub
                            ]
                        post_s += time.perf_counter() - t_post0

                        for local_i, pl_r in enumerate(planes_rot):
                            derotated_planes[cursor + local_i][r_idx] = derotate_planes(pl_r, R)

                    cursor += b_size
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    wall_s = time.perf_counter() - t_wall0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else None
    )

    return {
        "derotated_planes": derotated_planes,
        "model_type": model_type,
        "head_type": head_type,
        "hparams": hparams,
        "num_params_total": num_params_total,
        "device": str(device),
        "gpu_name": gpu_name,
        "peak_vram_gb": round(peak_vram_gb, 4) if peak_vram_gb is not None else None,
        "io_h5_s": round(io_s, 4),
        "gpu_forward_s": round(forward_s, 4),
        "postprocess_s": round(post_s, 4),
        "inference_wall_s": round(wall_s, 4),
    }


def _mean_std(values: Sequence[float]) -> dict[str, float | None]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def analyze_rotation_consistency(
    *,
    dataset_path: Path,
    shape_ids: list[str],
    rotations_so3: np.ndarray,
    derotated_planes: list[list[np.ndarray]],
    exclude_categories: Sequence[str] = DEFAULT_EXCLUDED_CATEGORIES,
    epsilon_rate: float = DEFAULT_EPSILON_RATE,
    angle_thresholds_deg: Sequence[float] = DEFAULT_ANGLE_THRESHOLDS,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute all three I-12 metric axes strictly in the canonical frame.

    Returns ``(metrics_dict, per_shape_rows, by_order_m_rows)``.
    """
    t0 = time.perf_counter()
    n_shapes = len(shape_ids)
    n_rots = int(rotations_so3.shape[0])
    angle_thresholds = tuple(float(a) for a in angle_thresholds_deg)

    # Load canonical points and GT planes once.
    pts_list: list[np.ndarray] = []
    gt_list: list[np.ndarray] = []
    cats: list[str] = []
    perts: list[str] = []
    bbox_diags: list[float] = []

    with h5py.File(str(dataset_path), "r") as h5f:
        for sid in shape_ids:
            grp = h5f[sid]
            pts = np.asarray(grp["points"][:], dtype=np.float32)
            gt = (
                np.asarray(grp["planar_symmetries"][:], dtype=np.float32).reshape(-1, 6)
                if "planar_symmetries" in grp
                else np.empty((0, 6), dtype=np.float32)
            )
            cat, pert = parse_shape_metadata(sid)
            pts_list.append(pts)
            gt_list.append(gt)
            cats.append(cat)
            perts.append(pert)
            bbox_diags.append(compute_bbox_diagonal(pts))

    # --- Axis 2: Accuracy vs GT for every rotation r = 0..R-1 at each angle threshold ---
    records_by_thr: dict[float, list[list[ShapeEvalRecord]]] = {
        thr: [[] for _ in range(n_rots)] for thr in angle_thresholds
    }
    for s_idx in range(n_shapes):
        for r_idx in range(n_rots):
            pl = derotated_planes[s_idx][r_idx]
            for thr in angle_thresholds:
                rec = evaluate_shape(
                    pts_list[s_idx],
                    pl,
                    gt_list[s_idx],
                    shape_id=shape_ids[s_idx],
                    category=cats[s_idx],
                    perturbation=perts[s_idx],
                    angle_threshold_deg=thr,
                    epsilon_rate=epsilon_rate,
                    eval_conf_threshold=None,  # already filtered by post-processing
                    matching_mode="closest",
                    dedup_gt_planes=False,
                )
                records_by_thr[thr][r_idx].append(rec)

    accuracy_vs_gt: dict[str, Any] = {}
    key_gt_metrics = (
        "mAP_standard",
        "mAP_symmetria",
        "micro_f1",
        "micro_precision",
        "micro_recall",
        "exact_match_rate",
        "fp_per_shape",
        "mae_deg_micro",
    )
    for thr in angle_thresholds:
        thr_key = f"at_{int(thr)}deg" if float(thr).is_integer() else f"at_{thr:g}deg"
        per_rot_agg: list[dict[str, Any]] = []
        for r_idx in range(n_rots):
            agg = aggregate_results(
                records_by_thr[thr][r_idx], exclude_categories=exclude_categories
            )
            per_rot_agg.append(
                {
                    "rotation_idx": r_idx,
                    "is_identity": (r_idx == 0),
                    "filtered": agg["filtered"],
                    "all": agg["all"],
                }
            )
        summary_flt: dict[str, Any] = {}
        r0_vs_rot_delta: dict[str, float | None] = {}
        for m in key_gt_metrics:
            vals = [entry["filtered"][m] for entry in per_rot_agg if entry["filtered"][m] is not None]
            summary_flt[m] = _mean_std(vals)
            v0 = per_rot_agg[0]["filtered"][m]
            v_non_id = [entry["filtered"][m] for entry in per_rot_agg[1:] if entry["filtered"][m] is not None]
            r0_vs_rot_delta[m] = (
                float(np.mean(v_non_id) - float(v0)) if (v0 is not None and v_non_id) else None
            )

        shape_ap_stds = [
            float(np.std([records_by_thr[thr][r][s].ap_standard for r in range(n_rots)], ddof=1))
            if n_rots > 1
            else 0.0
            for s in range(n_shapes)
        ]
        accuracy_vs_gt[thr_key] = {
            "angle_threshold_deg": thr,
            "per_rotation": per_rot_agg,
            "filtered_across_rotations": summary_flt,
            "r0_vs_non_identity_mean_delta": r0_vs_rot_delta,
            "per_shape_ap_std_mean": float(np.mean(shape_ap_stds)) if shape_ap_stds else None,
            "per_shape_ap_std_median": float(np.median(shape_ap_stds)) if shape_ap_stds else None,
        }

    # --- Axis 1 & Axis 3: Pairwise rotational stability & count stability by order m ---
    vs_id_all: list[dict[str, Any]] = []
    all_pairs_all: list[dict[str, Any]] = []
    non_id_pairs_all: list[dict[str, Any]] = []

    vs_id_shape_meds: list[float] = []
    all_pairs_shape_meds: list[float] = []
    non_id_shape_meds: list[float] = []

    # Per-order-m accumulators
    by_m_indices: dict[int, list[int]] = defaultdict(list)
    by_m_vs_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_m_vs_id_meds: dict[int, list[float]] = defaultdict(list)
    by_m_all_pairs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_m_all_pairs_meds: dict[int, list[float]] = defaultdict(list)

    by_cat_indices: dict[str, list[int]] = defaultdict(list)
    by_cat_vs_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat_vs_id_meds: dict[str, list[float]] = defaultdict(list)
    by_cat_all_pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat_all_pairs_meds: dict[str, list[float]] = defaultdict(list)

    per_shape_rows: list[dict[str, Any]] = []
    k_preds_matrix = np.zeros((n_shapes, n_rots), dtype=np.int64)

    for s_idx in range(n_shapes):
        m_gt = int(gt_list[s_idx].shape[0])
        cat = cats[s_idx]
        diag = bbox_diags[s_idx]
        by_m_indices[m_gt].append(s_idx)
        by_cat_indices[cat].append(s_idx)

        ks = [int(derotated_planes[s_idx][r].shape[0]) for r in range(n_rots)]
        k_preds_matrix[s_idx] = ks

        s_vs_id_angles: list[np.ndarray] = []
        s_all_angles: list[np.ndarray] = []
        s_non_id_angles: list[np.ndarray] = []

        for r1 in range(n_rots):
            for r2 in range(r1 + 1, n_rots):
                res = match_plane_sets_hungarian(
                    derotated_planes[s_idx][r1],
                    derotated_planes[s_idx][r2],
                    bbox_diag=diag,
                    epsilon_rate=epsilon_rate,
                )
                all_pairs_all.append(res)
                by_m_all_pairs[m_gt].append(res)
                by_cat_all_pairs[cat].append(res)
                if res["matched_count"] > 0:
                    s_all_angles.append(res["angles_deg"])
                if r1 == 0:
                    vs_id_all.append(res)
                    by_m_vs_id[m_gt].append(res)
                    by_cat_vs_id[cat].append(res)
                    if res["matched_count"] > 0:
                        s_vs_id_angles.append(res["angles_deg"])
                else:
                    non_id_pairs_all.append(res)
                    if res["matched_count"] > 0:
                        s_non_id_angles.append(res["angles_deg"])

        vs_id_med = float(np.median(np.concatenate(s_vs_id_angles))) if s_vs_id_angles else None
        vs_id_max = float(np.max(np.concatenate(s_vs_id_angles))) if s_vs_id_angles else None
        all_med = float(np.median(np.concatenate(s_all_angles))) if s_all_angles else None
        non_id_med = float(np.median(np.concatenate(s_non_id_angles))) if s_non_id_angles else None

        if vs_id_med is not None:
            vs_id_shape_meds.append(vs_id_med)
            by_m_vs_id_meds[m_gt].append(vs_id_med)
            by_cat_vs_id_meds[cat].append(vs_id_med)
        if all_med is not None:
            all_pairs_shape_meds.append(all_med)
            by_m_all_pairs_meds[m_gt].append(all_med)
            by_cat_all_pairs_meds[cat].append(all_med)
        if non_id_med is not None:
            non_id_shape_meds.append(non_id_med)

        row: dict[str, Any] = {
            "shape_id": shape_ids[s_idx],
            "category": cat,
            "perturbation": perts[s_idx],
            "k_gt": m_gt,
            "k_pred_mean": float(np.mean(ks)),
            "k_pred_std": float(np.std(ks, ddof=1)) if n_rots > 1 else 0.0,
            "k_exact_constant": int(len(set(ks)) == 1),
            "k_all_match_gt": int(all(k == m_gt for k in ks)),
            "vs_id_median_deg": "" if vs_id_med is None else round(vs_id_med, 6),
            "vs_id_max_deg": "" if vs_id_max is None else round(vs_id_max, 6),
            "all_pairs_median_deg": "" if all_med is None else round(all_med, 6),
        }
        for r_idx in range(n_rots):
            row[f"k_pred_r{r_idx}"] = ks[r_idx]
        for thr in angle_thresholds:
            tag = f"{int(thr)}deg" if float(thr).is_integer() else f"{thr:g}deg"
            aps = [records_by_thr[thr][r][s_idx].ap_standard for r in range(n_rots)]
            row[f"ap_std_{tag}_r0"] = round(float(aps[0]), 6)
            row[f"ap_std_{tag}_mean"] = round(float(np.mean(aps)), 6)
            row[f"ap_std_{tag}_std"] = round(float(np.std(aps, ddof=1)) if n_rots > 1 else 0.0, 6)
        per_shape_rows.append(row)

    rotational_stability = {
        "vs_identity": _summarize_pair_comparisons(vs_id_all, vs_id_shape_meds, epsilon_rate),
        "all_pairs": _summarize_pair_comparisons(all_pairs_all, all_pairs_shape_meds, epsilon_rate),
        "non_identity_pairs": _summarize_pair_comparisons(non_id_pairs_all, non_id_shape_meds, epsilon_rate),
    }

    def _build_group_summary(
        indices: list[int],
        vs_id_list: list[dict[str, Any]],
        vs_id_meds_list: list[float],
        all_list: list[dict[str, Any]],
        all_meds_list: list[float],
        *,
        m_gt_exact: int | None = None,
    ) -> dict[str, Any]:
        sub_k = k_preds_matrix[indices]  # (G, R)
        sub_gt = np.asarray([gt_list[i].shape[0] for i in indices], dtype=np.int64)[:, None]
        within_stds = np.std(sub_k, axis=1, ddof=1) if n_rots > 1 else np.zeros(len(indices))
        exact_const = np.all(sub_k == sub_k[:, [0]], axis=1)
        match_id = (sub_k[:, 1:] == sub_k[:, [0]]) if n_rots > 1 else np.ones((len(indices), 1), dtype=bool)
        abs_diff_id = np.abs(sub_k[:, 1:] - sub_k[:, [0]]) if n_rots > 1 else np.zeros((len(indices), 1))
        match_gt = sub_k == sub_gt
        all_match_gt = np.all(match_gt, axis=1)

        out: dict[str, Any] = {
            "n_shapes": len(indices),
            "count_stability": {
                "mean_k_pred": float(np.mean(sub_k)),
                "mean_within_shape_std_k": float(np.mean(within_stds)),
                "exact_k_constant_rate": float(np.mean(exact_const)),
                "k_match_identity_rate": float(np.mean(match_id)),
                "mean_abs_k_diff_vs_identity": float(np.mean(abs_diff_id)),
                "k_match_gt_rate": float(np.mean(match_gt)),
                "k_match_gt_all_rot_rate": float(np.mean(all_match_gt)),
            },
            "rotational_stability": {
                "vs_identity": _summarize_pair_comparisons(vs_id_list, vs_id_meds_list, epsilon_rate),
                "all_pairs": _summarize_pair_comparisons(all_list, all_meds_list, epsilon_rate),
            },
            "accuracy_vs_gt": {},
        }
        if m_gt_exact is not None:
            out["m_gt"] = m_gt_exact
        for thr in angle_thresholds:
            thr_key = f"at_{int(thr)}deg" if float(thr).is_integer() else f"at_{thr:g}deg"
            maps = [
                float(np.mean([records_by_thr[thr][r][i].ap_standard for i in indices]))
                for r in range(n_rots)
            ]
            exacts = [
                float(np.mean([records_by_thr[thr][r][i].exact_match for i in indices]))
                for r in range(n_rots)
            ]
            fps = [
                float(np.mean([records_by_thr[thr][r][i].fp for i in indices]))
                for r in range(n_rots)
            ]
            out["accuracy_vs_gt"][thr_key] = {
                "mAP_standard": _mean_std(maps),
                "exact_match_rate": _mean_std(exacts),
                "fp_per_shape": _mean_std(fps),
            }
        return out

    by_order_m: dict[str, Any] = {}
    by_order_m_rows: list[dict[str, Any]] = []
    for m_gt in sorted(by_m_indices.keys()):
        grp = _build_group_summary(
            by_m_indices[m_gt],
            by_m_vs_id[m_gt],
            by_m_vs_id_meds[m_gt],
            by_m_all_pairs[m_gt],
            by_m_all_pairs_meds[m_gt],
            m_gt_exact=m_gt,
        )
        by_order_m[str(m_gt)] = grp
        cs = grp["count_stability"]
        rs_id = grp["rotational_stability"]["vs_identity"]
        rs_all = grp["rotational_stability"]["all_pairs"]
        gt1 = grp["accuracy_vs_gt"].get("at_1deg", {})
        gt3 = grp["accuracy_vs_gt"].get("at_3deg", {})
        by_order_m_rows.append(
            {
                "m_gt": m_gt,
                "n_shapes": grp["n_shapes"],
                "mean_k_pred": round(cs["mean_k_pred"], 4),
                "within_shape_std_k": round(cs["mean_within_shape_std_k"], 4),
                "exact_k_constant_rate": round(cs["exact_k_constant_rate"], 4),
                "k_match_identity_rate": round(cs["k_match_identity_rate"], 4),
                "k_match_gt_rate": round(cs["k_match_gt_rate"], 4),
                "k_match_gt_all_rot_rate": round(cs["k_match_gt_all_rot_rate"], 4),
                "vs_id_median_deg": "" if rs_id.get("median_deg") is None else round(rs_id["median_deg"], 4),
                "vs_id_pct_lt_1deg": "" if rs_id.get("pct_lt_1deg") is None else round(rs_id["pct_lt_1deg"], 2),
                "vs_id_pct_lt_2deg": "" if rs_id.get("pct_lt_2deg") is None else round(rs_id["pct_lt_2deg"], 2),
                "all_pairs_median_deg": "" if rs_all.get("median_deg") is None else round(rs_all["median_deg"], 4),
                "all_pairs_pct_lt_2deg": "" if rs_all.get("pct_lt_2deg") is None else round(rs_all["pct_lt_2deg"], 2),
                "vs_id_set_f1_2deg": "" if rs_id.get("micro_set_f1_ang_2deg") is None else round(rs_id["micro_set_f1_ang_2deg"], 4),
                "mAP_1deg_mean": "" if not gt1 else round(gt1["mAP_standard"]["mean"], 4),
                "mAP_1deg_std": "" if not gt1 else round(gt1["mAP_standard"]["std"], 4),
                "mAP_3deg_mean": "" if not gt3 else round(gt3["mAP_standard"]["mean"], 4),
                "mAP_3deg_std": "" if not gt3 else round(gt3["mAP_standard"]["std"], 4),
            }
        )

    by_k_bucket: dict[str, Any] = {}
    for b_label, pred_fn in K_BUCKETS:
        b_indices = [i for i in range(n_shapes) if pred_fn(int(gt_list[i].shape[0]))]
        if not b_indices:
            continue
        b_ms = sorted({int(gt_list[i].shape[0]) for i in b_indices})
        b_vs_id = [r for m in b_ms for r in by_m_vs_id[m]]
        b_vs_id_meds = [v for m in b_ms for v in by_m_vs_id_meds[m]]
        b_all = [r for m in b_ms for r in by_m_all_pairs[m]]
        b_all_meds = [v for m in b_ms for v in by_m_all_pairs_meds[m]]
        by_k_bucket[b_label] = _build_group_summary(
            b_indices, b_vs_id, b_vs_id_meds, b_all, b_all_meds
        )

    by_category: dict[str, Any] = {}
    for cat in sorted(by_cat_indices.keys()):
        by_category[cat] = _build_group_summary(
            by_cat_indices[cat],
            by_cat_vs_id[cat],
            by_cat_vs_id_meds[cat],
            by_cat_all_pairs[cat],
            by_cat_all_pairs_meds[cat],
        )

    # Pre-registered I-12 criterion indicators (Astra + Neon Extra)
    rs_id = rotational_stability["vs_identity"]
    rs_all = rotational_stability["all_pairs"]
    id_med = rs_id.get("median_deg")
    id_lt2 = rs_id.get("pct_lt_2deg")
    all_med = rs_all.get("median_deg")
    all_lt2 = rs_all.get("pct_lt_2deg")
    criteria_i12 = {
        "equivariant_threshold_median_deg": 1.0,
        "equivariant_threshold_pct_lt_2deg": 90.0,
        "non_equivariant_threshold_median_deg": 5.0,
        "vs_identity_median_deg": id_med,
        "vs_identity_pct_lt_2deg": id_lt2,
        "all_pairs_median_deg": all_med,
        "all_pairs_pct_lt_2deg": all_lt2,
        "meets_equivariant_vs_identity": (
            id_med is not None and id_lt2 is not None and id_med < 1.0 and id_lt2 >= 90.0
        ),
        "meets_equivariant_all_pairs": (
            all_med is not None and all_lt2 is not None and all_med < 1.0 and all_lt2 >= 90.0
        ),
        "meets_non_equivariant_vs_identity": (id_med is not None and id_med > 5.0),
        "meets_non_equivariant_all_pairs": (all_med is not None and all_med > 5.0),
    }

    metrics = {
        "rotational_stability": rotational_stability,
        "accuracy_vs_gt": accuracy_vs_gt,
        "by_order_m": by_order_m,
        "by_k_bucket": by_k_bucket,
        "by_category": by_category,
        "criteria_i12": criteria_i12,
        "analysis_wall_s": round(time.perf_counter() - t0, 4),
    }
    return metrics, per_shape_rows, by_order_m_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def resolve_postprocess_config(args: argparse.Namespace, head_type: str) -> PostprocessConfig:
    """Resolve frozen post-processing policy per head_type unless explicitly overridden."""
    if args.dbscan_min_samples is None:
        min_samples = 1 if head_type in ("global", "query_attn") else 10
    else:
        min_samples = int(args.dbscan_min_samples)
    return PostprocessConfig(
        mode=str(args.postprocess_mode),
        conf_threshold=float(args.conf_threshold),
        dbscan_eps=float(args.dbscan_eps),
        dbscan_min_samples=min_samples,
        cluster_rep=str(args.cluster_rep),
        dbscan_backend=str(args.dbscan_backend),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="I-12 SO(3) rotation consistency evaluator for 3D reflection symmetry plane models."
    )
    src_grp = p.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--checkpoint", type=Path, help="Path to LightningSymmetryModel .ckpt file.")
    src_grp.add_argument(
        "--from-predictions",
        type=Path,
        help="CPU-only re-scoring mode: path to a saved derotated_predictions.npz.",
    )
    p.add_argument("--dataset", type=Path, required=True, help="Path to HDF5 test/valid dataset (refuses train.h5).")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory to write summary.json and CSVs.")
    p.add_argument("--run-name", type=str, default=None, help="Human-readable run identifier.")
    p.add_argument("--num-shapes", type=int, default=DEFAULT_NUM_SHAPES, help="Stratified subset size (0 = all eligible).")
    p.add_argument("--subset-seed", type=int, default=DEFAULT_SUBSET_SEED, help="RNG seed for stratified subset selection.")
    p.add_argument("--num-rotations", type=int, default=DEFAULT_NUM_ROTATIONS, help="Number of SO(3) rotations (r=0 is I_3).")
    p.add_argument("--rotation-seed", type=int, default=DEFAULT_ROTATION_SEED, help="RNG seed for SO(3) rotations.")
    p.add_argument(
        "--exclude-categories",
        type=str,
        default=",".join(DEFAULT_EXCLUDED_CATEGORIES),
        help="Comma-separated categories excluded from sampling and filtered metrics (default: cylinder,revolution).",
    )
    p.add_argument("--epsilon-rate", type=float, default=DEFAULT_EPSILON_RATE, help="Plane distance tolerance fraction of bbox_diag.")
    p.add_argument("--postprocess-mode", type=str, default="dbscan", choices=VALID_POSTPROCESS_MODES)
    p.add_argument("--conf-threshold", type=float, default=0.9)
    p.add_argument("--dbscan-eps", type=float, default=0.015)
    p.add_argument(
        "--dbscan-min-samples",
        type=int,
        default=None,
        help="DBSCAN min_samples (default: auto -> 1 for global/query heads, 10 for dense heads).",
    )
    p.add_argument("--cluster-rep", type=str, default="mean", choices=VALID_CLUSTER_REPS)
    p.add_argument("--dbscan-backend", type=str, default="veronese_ball_tree", choices=VALID_DBSCAN_BACKENDS)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=str, default="0", help="CPU worker processes for post-processing (int or 'auto').")
    p.add_argument("--amp", type=str, default="none", choices=("none", "fp16", "bf16"))
    p.add_argument("--allow-tf32", action="store_true", help="Allow TF32 (default: False for strict FP32).")
    p.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save compact derotated_predictions.npz for CPU re-verification (default: True).",
    )
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting a different prior summary in --output-dir.")
    p.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dataset_path = args.dataset.expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    refuse_train_split(dataset_path)

    output_dir = args.output_dir.expanduser().resolve()
    exclude_cats = tuple(c.strip() for c in str(args.exclude_categories).split(",") if c.strip())
    workers = parse_workers(args.workers)
    dataset_name = infer_dataset_name(dataset_path)
    git_commit, git_dirty = get_git_info()
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    predictions_sha256: str | None = None
    predictions_path_out: str | None = None
    checkpoint_path: Path | None = None
    checkpoint_sha256: str | None = None
    postprocess_params: dict[str, Any] | None = None
    runtime_info: dict[str, Any] = {}
    model_info: dict[str, Any] = {}

    if args.from_predictions is not None:
        pred_path = args.from_predictions.expanduser().resolve()
        if not pred_path.is_file():
            raise FileNotFoundError(f"Predictions file not found: {pred_path}")
        predictions_sha256 = compute_file_sha256(pred_path)
        predictions_path_out = str(pred_path)
        shape_ids, rotations_so3, derotated_planes, saved_meta = load_derotated_predictions_npz(pred_path)
        checkpoint_sha256 = saved_meta.get("checkpoint_sha256")
        refuse_foreign_output(output_dir, dataset_path, checkpoint_sha256, overwrite=args.overwrite)
        postprocess_params = saved_meta.get("postprocess_params")
        model_info = {
            "model_type": "from_predictions",
            "source_model_type": saved_meta.get("model_type"),
            "head_type": saved_meta.get("head_type"),
            "hparams": saved_meta.get("hparams"),
        }
        runtime_info = {"device": "cpu", "mode": "from_predictions"}
        run_name = args.run_name or saved_meta.get("run_name") or f"{pred_path.stem}_rot_consistency"
        subset_seed = saved_meta.get("subset_seed")
        rotation_seed = saved_meta.get("rotation_seed")
    else:
        from src.metrics.adapters import inspect_checkpoint_metadata

        checkpoint_path = args.checkpoint.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        checkpoint_sha256 = compute_file_sha256(checkpoint_path)
        refuse_foreign_output(output_dir, dataset_path, checkpoint_sha256, overwrite=args.overwrite)

        model_type, head_type = inspect_checkpoint_metadata(checkpoint_path)
        post_config = resolve_postprocess_config(args, head_type)
        postprocess_params = post_config.to_dict()

        shape_ids = select_stratified_subset(
            dataset_path,
            num_shapes=int(args.num_shapes),
            seed=int(args.subset_seed),
            exclude_categories=exclude_cats,
        )
        rotations_so3 = generate_so3_rotations(
            num_rotations=int(args.num_rotations),
            seed=int(args.rotation_seed),
        )
        run_name = args.run_name or f"{checkpoint_path.parent.parent.name}_rot_consistency"
        subset_seed = int(args.subset_seed)
        rotation_seed = int(args.rotation_seed)

        infer_out = run_model_on_rotations(
            checkpoint_path,
            dataset_path,
            shape_ids,
            rotations_so3,
            post_config=post_config,
            device_str=args.device,
            batch_size=int(args.batch_size),
            workers=workers,
            amp_mode=args.amp,
            allow_tf32=bool(args.allow_tf32),
            show_progress=not args.no_progress,
        )
        derotated_planes = infer_out["derotated_planes"]
        model_info = {
            "model_type": infer_out["model_type"],
            "head_type": infer_out["head_type"],
            "num_params_total": infer_out["num_params_total"],
            "hparams": infer_out["hparams"],
        }
        runtime_info = {
            "device": infer_out["device"],
            "gpu_name": infer_out["gpu_name"],
            "peak_vram_gb": infer_out["peak_vram_gb"],
            "batch_size": int(args.batch_size),
            "workers": workers,
            "amp": args.amp,
            "tf32": bool(args.allow_tf32),
            "io_h5_s": infer_out["io_h5_s"],
            "gpu_forward_s": infer_out["gpu_forward_s"],
            "postprocess_s": infer_out["postprocess_s"],
            "inference_wall_s": infer_out["inference_wall_s"],
        }

        if args.save_predictions:
            npz_out = output_dir / "derotated_predictions.npz"
            save_derotated_predictions_npz(
                npz_out,
                shape_ids=shape_ids,
                rotations_so3=rotations_so3,
                derotated_planes=derotated_planes,
                meta={
                    "run_name": run_name,
                    "checkpoint_path": str(checkpoint_path),
                    "checkpoint_sha256": checkpoint_sha256,
                    "model_type": infer_out["model_type"],
                    "head_type": infer_out["head_type"],
                    "hparams": infer_out["hparams"],
                    "dataset_name": dataset_name,
                    "dataset_path": str(dataset_path),
                    "subset_seed": subset_seed,
                    "rotation_seed": rotation_seed,
                    "exclude_categories": list(exclude_cats),
                    "postprocess_params": postprocess_params,
                },
            )
            predictions_path_out = str(npz_out)
            predictions_sha256 = compute_file_sha256(npz_out)

    metrics, per_shape_rows, by_order_m_rows = analyze_rotation_consistency(
        dataset_path=dataset_path,
        shape_ids=shape_ids,
        rotations_so3=rotations_so3,
        derotated_planes=derotated_planes,
        exclude_categories=exclude_cats,
        epsilon_rate=float(args.epsilon_rate),
        angle_thresholds_deg=DEFAULT_ANGLE_THRESHOLDS,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "per_shape.csv", per_shape_rows)
    _write_csv(output_dir / "by_order_m.csv", by_order_m_rows)

    summary = {
        "schema_version": "1.0",
        "experiment": "I-12_rotation_consistency",
        "timestamp_utc": timestamp_utc,
        "run_name": run_name,
        "traceability": {
            "dataset_name": dataset_name,
            "dataset_path": str(dataset_path),
            "split": infer_split(dataset_path),
            "num_shapes": len(shape_ids),
            "shape_ids_sha256": compute_shape_ids_sha256(shape_ids),
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
            "checkpoint_sha256": checkpoint_sha256,
            "predictions_path": predictions_path_out,
            "predictions_sha256": predictions_sha256,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
        "model": model_info,
        "config": {
            "subset_strategy": "stratified_category_k_gt",
            "num_shapes_requested": int(args.num_shapes),
            "num_shapes_evaluated": len(shape_ids),
            "subset_seed": subset_seed,
            "exclude_categories": list(exclude_cats),
            "num_rotations": int(rotations_so3.shape[0]),
            "rotation_seed": rotation_seed,
            "rotations_so3": rotations_so3.tolist(),
            "epsilon_rate": float(args.epsilon_rate),
            "angle_thresholds_deg": list(DEFAULT_ANGLE_THRESHOLDS),
            "postprocess_params": postprocess_params,
        },
        "runtime": {**runtime_info, "analysis_wall_s": metrics["analysis_wall_s"]},
        "rotational_stability": metrics["rotational_stability"],
        "accuracy_vs_gt": metrics["accuracy_vs_gt"],
        "by_order_m": metrics["by_order_m"],
        "by_k_bucket": metrics["by_k_bucket"],
        "by_category": metrics["by_category"],
        "criteria_i12": metrics["criteria_i12"],
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Compact console readout
    rs_id = summary["rotational_stability"]["vs_identity"]
    rs_all = summary["rotational_stability"]["all_pairs"]
    gt1 = summary["accuracy_vs_gt"]["at_1deg"]["filtered_across_rotations"]["mAP_standard"]
    gt3 = summary["accuracy_vs_gt"]["at_3deg"]["filtered_across_rotations"]["mAP_standard"]
    print(
        f"[I-12] {run_name} | N={len(shape_ids)} x R={rotations_so3.shape[0]} | "
        f"vs_id med={rs_id.get('median_deg'):.3f} deg (<1°:{rs_id.get('pct_lt_1deg'):.1f}%, <2°:{rs_id.get('pct_lt_2deg'):.1f}%) | "
        f"all_pairs med={rs_all.get('median_deg'):.3f} deg (<2°:{rs_all.get('pct_lt_2deg'):.1f}%) | "
        f"Flt mAP@1°={gt1['mean']:.4f}+/-{gt1['std']:.4f} | "
        f"Flt mAP@3°={gt3['mean']:.4f}+/-{gt3['std']:.4f}"
        if rs_id.get("median_deg") is not None and rs_all.get("median_deg") is not None
        else f"[I-12] {run_name} | N={len(shape_ids)} x R={rotations_so3.shape[0]} | no matched pairs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
