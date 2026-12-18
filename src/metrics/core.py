"""Pure NumPy evaluation engine ("El Juez") for 3D reflection symmetry plane detection.

All metrics share a single, confidence-sorted 1-to-1 matching pass using the full
official geometric criterion:
  1. Angular cosine distance: 1 - |dot(n_pred, n_gt)| < 1 - cos(radians(angle_deg))
  2. Plane distance:          |dot(n_pred, p_gt - p_pred)| < epsilon_rate * bbox_diag
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

import numpy as np


DEFAULT_EXCLUDED_CATEGORIES = ("cylinder", "revolution")
K_BUCKETS = (
    ("K=0", lambda k: k == 0),
    ("K=1", lambda k: k == 1),
    ("K=2-3", lambda k: 2 <= k <= 3),
    ("K=4-5", lambda k: 4 <= k <= 5),
    ("K>=6", lambda k: k >= 6),
)


@dataclass(frozen=True)
class ShapeEvalRecord:
    """Compact per-shape evaluation result (no point clouds retained in RAM)."""

    shape_id: str
    category: str
    perturbation: str
    k_gt: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    ap_symmetria: float
    ap_standard: float
    phc: float
    shape_precision: float
    shape_recall: float
    shape_f1: float
    exact_match: bool
    bbox_diag: float
    tp_angle_errors_deg: tuple[float, ...]
    tp_dist_errors: tuple[float, ...]
    tp_dist_errors_rel: tuple[float, ...]
    pr_11pt: tuple[float, ...]  # 11 interpolated precision values at recalls 0.0..1.0
    # GT planes merged away by ``dedup_gt_planes`` (0 when deduplication is off).
    gt_dedup_removed: int = 0

    @property
    def shape_mae_deg(self) -> float | None:
        if not self.tp_angle_errors_deg:
            return None
        return float(np.mean(self.tp_angle_errors_deg))

    @property
    def shape_dist_err(self) -> float | None:
        if not self.tp_dist_errors:
            return None
        return float(np.mean(self.tp_dist_errors))

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "shape_id": self.shape_id,
            "category": self.category,
            "perturbation": self.perturbation,
            "k_gt": self.k_gt,
            "n_pred": self.n_pred,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "ap_symmetria": self.ap_symmetria,
            "ap_standard": self.ap_standard,
            "phc": self.phc,
            "shape_precision": self.shape_precision,
            "shape_recall": self.shape_recall,
            "shape_f1": self.shape_f1,
            "exact_match": int(self.exact_match),
            "shape_mae_deg": "" if self.shape_mae_deg is None else self.shape_mae_deg,
            "shape_dist_err": "" if self.shape_dist_err is None else self.shape_dist_err,
            "bbox_diag": self.bbox_diag,
        }


def parse_shape_metadata(shape_id: str) -> tuple[str, str]:
    """Extract (category, perturbation) from a Symmetria or generic shape_id.

    Examples:
        '000013-citrus-uniform' -> ('citrus', 'uniform')
        '000029-m_convexities-clean' -> ('m_convexities', 'clean')
        '10654ea604644c8eca7ed590d69b9804' -> ('unknown', 'unknown')
    """
    parts = shape_id.split("-")
    if len(parts) >= 3:
        return parts[1], "-".join(parts[2:])
    if len(parts) == 2:
        return parts[1], "unknown"
    return "unknown", "unknown"


def compute_bbox_diagonal(points: np.ndarray) -> float:
    """Return Euclidean diagonal length of the axis-aligned bounding box of (N, 3) points."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return 0.0
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points shape (N, 3), got {pts.shape}")
    span = pts.max(axis=0) - pts.min(axis=0)
    return float(np.linalg.norm(span))


def safe_normalize_normals(normals: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2-normalize (M, 3) normal vectors safely; zero or non-finite rows become zeros (FPs)."""
    arr = np.asarray(normals, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(0, 3)
    finite_rows = np.all(np.isfinite(arr), axis=1)
    out = np.zeros_like(arr, dtype=np.float64)
    if not np.any(finite_rows):
        return out
    finite_arr = arr[finite_rows]
    norms = np.linalg.norm(finite_arr, axis=1, keepdims=True)
    valid_local = np.isfinite(norms[:, 0]) & (norms[:, 0] > eps)
    if np.any(valid_local):
        valid_indices = np.flatnonzero(finite_rows)[valid_local]
        out[valid_indices] = finite_arr[valid_local] / norms[valid_local]
    return out


def interpolate_pr_curve_11pt(
    recalls: Sequence[float],
    precisions: Sequence[float],
) -> tuple[float, ...]:
    """Compute standard 11-point interpolated precision curve at recall grid 0.0..1.0."""
    recall_grid = np.arange(11, dtype=np.float64) / 10.0
    if not recalls:
        return tuple(0.0 for _ in range(11))
    rec_arr = np.asarray(recalls, dtype=np.float64)
    prec_arr = np.asarray(precisions, dtype=np.float64)
    out = []
    for r in recall_grid:
        # 1e-12 guard avoids IEEE-754 misses such as 3/5 (0.6) vs linspace (0.6000000000000001)
        mask = rec_arr >= (r - 1e-12)
        out.append(float(prec_arr[mask].max()) if np.any(mask) else 0.0)
    return tuple(out)


def dedup_gt_planes_array(
    gt_planes: np.ndarray,
    bbox_diag: float,
    *,
    angle_deg: float = 1.0,
    epsilon_rate: float = 0.01,
) -> tuple[np.ndarray, int]:
    """Merge duplicated GT planes: angle < ``angle_deg`` AND same offset.

    Two GT planes are duplicates when their (antipodal-invariant) normals differ by less
    than ``angle_deg`` and the point-to-plane distance between them is below
    ``epsilon_rate * bbox_diag`` (the same tolerance the matcher uses). The first plane of
    each group is kept (order-stable). With 1-to-1 matching a duplicated GT plane is a
    guaranteed false negative for every model, hence this opt-in correction.

    Returns ``(kept_planes (K', 6), n_removed)``. Non-finite rows are never merged.
    """
    gts = np.asarray(gt_planes, dtype=np.float64)
    if gts.ndim != 2 or gts.shape[1] != 6 or gts.shape[0] < 2:
        return gts, 0

    finite = np.all(np.isfinite(gts), axis=1)
    normals = safe_normalize_normals(np.where(finite[:, None], gts[:, 0:3], 0.0))
    points = np.where(finite[:, None], gts[:, 3:6], 0.0)
    cos_thresh = 1.0 - math.cos(math.radians(angle_deg))
    dist_thresh = bbox_diag * epsilon_rate

    keep: list[int] = []
    for i in range(gts.shape[0]):
        duplicate = False
        if finite[i] and np.linalg.norm(normals[i]) > 1e-8:
            for j in keep:
                if not finite[j]:
                    continue
                cos_dist = 1.0 - abs(float(normals[i] @ normals[j]))
                if cos_dist >= cos_thresh:
                    continue
                if abs(float(normals[j] @ (points[i] - points[j]))) < dist_thresh:
                    duplicate = True
                    break
        if not duplicate:
            keep.append(i)
    return gts[keep], int(gts.shape[0] - len(keep))


def evaluate_shape(
    points: np.ndarray,
    pred_planes: np.ndarray | None,
    gt_planes: np.ndarray | None,
    *,
    dedup_gt_planes: bool = False,
    dedup_angle_deg: float = 1.0,
    **kwargs: Any,
) -> ShapeEvalRecord:
    """Evaluate one shape; optionally deduplicate GT planes first (default: off).

    See ``_evaluate_shape_impl`` for the remaining keyword arguments. With
    ``dedup_gt_planes=True`` GT planes closer than ``dedup_angle_deg`` and within the
    ``epsilon_rate`` offset tolerance are merged before matching, and the number removed is
    reported in ``ShapeEvalRecord.gt_dedup_removed``.
    """
    if not dedup_gt_planes or gt_planes is None:
        return _evaluate_shape_impl(points, pred_planes, gt_planes, **kwargs)

    gts = np.asarray(gt_planes)
    if gts.ndim != 2 or gts.shape[1] != 6 or gts.shape[0] < 2:
        return _evaluate_shape_impl(points, pred_planes, gt_planes, **kwargs)

    deduped, n_removed = dedup_gt_planes_array(
        gts,
        compute_bbox_diagonal(points),
        angle_deg=dedup_angle_deg,
        epsilon_rate=float(kwargs.get("epsilon_rate", 0.01)),
    )
    record = _evaluate_shape_impl(points, pred_planes, deduped, **kwargs)
    return replace(record, gt_dedup_removed=n_removed)


def _evaluate_shape_impl(
    points: np.ndarray,
    pred_planes: np.ndarray | None,
    gt_planes: np.ndarray | None,
    *,
    shape_id: str = "",
    category: str | None = None,
    perturbation: str | None = None,
    angle_threshold_deg: float = 1.0,
    epsilon_rate: float = 0.01,
    eval_conf_threshold: float | None = None,
    matching_mode: str = "closest",
    normalize_normals: bool = True,
) -> ShapeEvalRecord:
    """Evaluate predictions for a single 3D shape using the full official criterion.

    Args:
        points: Point cloud of shape (N, 3).
        pred_planes: Array of shape (P, 7) [nx, ny, nz, px, py, pz, conf] or (P, 6).
        gt_planes: Array of shape (K, 6) [nx, ny, nz, px, py, pz], or None/empty.
        eval_conf_threshold: Keep predictions with conf > eval_conf_threshold.
            Pass None to disable extra confidence filtering (keep all predictions).
        matching_mode: 'closest' (default, order-independent) or 'first'
            (literal replica of legacy eval_script.py).
    """
    if matching_mode not in ("closest", "first"):
        raise ValueError(f"Unsupported matching_mode={matching_mode!r}; use 'closest' or 'first'.")

    if category is None or perturbation is None:
        parsed_cat, parsed_pert = parse_shape_metadata(shape_id)
        if category is None:
            category = parsed_cat
        if perturbation is None:
            perturbation = parsed_pert

    bbox_diag = compute_bbox_diagonal(points)

    # Normalize inputs into (P, 7) and (K, 6) float64 arrays.
    if pred_planes is None or np.asarray(pred_planes).size == 0:
        preds = np.empty((0, 7), dtype=np.float64)
    else:
        preds = np.asarray(pred_planes, dtype=np.float64)
        if preds.ndim == 1:
            preds = preds.reshape(1, -1)
        if preds.shape[1] == 6:
            ones = np.ones((preds.shape[0], 1), dtype=np.float64)
            preds = np.concatenate([preds, ones], axis=1)
        elif preds.shape[1] != 7:
            raise ValueError(f"Expected pred_planes with 6 or 7 columns, got shape {preds.shape}")

    if gt_planes is None or np.asarray(gt_planes).size == 0:
        gts = np.empty((0, 6), dtype=np.float64)
    else:
        gts = np.asarray(gt_planes, dtype=np.float64)
        if gts.ndim == 1:
            if gts.shape[0] != 6:
                raise ValueError(f"Expected 1D gt_planes of length 6, got shape {gts.shape}")
            gts = gts.reshape(1, 6)
        elif gts.ndim != 2 or gts.shape[1] != 6:
            raise ValueError(f"Expected gt_planes with shape (K, 6), got {gts.shape}")

    # 1. Confidence filter (strict > matching Symmetria official eval_script.py)
    if eval_conf_threshold is not None and preds.shape[0] > 0:
        preds = preds[np.isfinite(preds[:, 6]) & (preds[:, 6] > eval_conf_threshold)]

    # 2. Sort predictions by descending confidence (stable sort; NaN conf sorted last)
    if preds.shape[0] > 1:
        sort_keys = np.where(np.isfinite(preds[:, 6]), -preds[:, 6], np.inf)
        order = np.argsort(sort_keys, kind="mergesort")
        preds = preds[order]

    p_count = int(preds.shape[0])
    k_gt = int(gts.shape[0])

    # 3. Handle degenerate empty cases explicitly
    if k_gt == 0:
        perfect_empty = p_count == 0
        score = 1.0 if perfect_empty else 0.0
        return ShapeEvalRecord(
            shape_id=shape_id,
            category=category,
            perturbation=perturbation,
            k_gt=0,
            n_pred=p_count,
            tp=0,
            fp=p_count,
            fn=0,
            ap_symmetria=score,
            ap_standard=score,
            phc=score,
            shape_precision=score,
            shape_recall=score,
            shape_f1=score,
            exact_match=perfect_empty,
            bbox_diag=bbox_diag,
            tp_angle_errors_deg=(),
            tp_dist_errors=(),
            tp_dist_errors_rel=(),
            pr_11pt=tuple(0.0 for _ in range(11)),
        )

    if p_count == 0:
        return ShapeEvalRecord(
            shape_id=shape_id,
            category=category,
            perturbation=perturbation,
            k_gt=k_gt,
            n_pred=0,
            tp=0,
            fp=0,
            fn=k_gt,
            ap_symmetria=0.0,
            ap_standard=0.0,
            phc=0.0,
            shape_precision=0.0,
            shape_recall=0.0,
            shape_f1=0.0,
            exact_match=False,
            bbox_diag=bbox_diag,
            tp_angle_errors_deg=(),
            tp_dist_errors=(),
            tp_dist_errors_rel=(),
            pr_11pt=tuple(0.0 for _ in range(11)),
        )

    # 4. Pairwise geometric distances (angle + plane distance)
    pred_finite = np.all(np.isfinite(preds[:, 0:6]), axis=1)
    gt_finite = np.all(np.isfinite(gts[:, 0:6]), axis=1)

    if normalize_normals:
        pred_n = safe_normalize_normals(preds[:, 0:3])
        gt_n = safe_normalize_normals(gts[:, 0:3])
    else:
        pred_n = np.where(pred_finite[:, None], preds[:, 0:3], 0.0)
        gt_n = np.where(gt_finite[:, None], gts[:, 0:3], 0.0)
    pred_p = np.where(pred_finite[:, None], preds[:, 3:6], 0.0)
    gt_p = np.where(gt_finite[:, None], gts[:, 3:6], 0.0)

    theta_cos = 1.0 - math.cos(math.radians(angle_threshold_deg))
    dist_thresh = bbox_diag * epsilon_rate

    raw_abs_dots = np.abs(pred_n @ gt_n.T)  # (P, K)
    cos_dists = 1.0 - raw_abs_dots
    angle_errors_deg = np.degrees(np.arccos(np.clip(raw_abs_dots, 0.0, 1.0)))

    # SymPlane.get_distances: |dot(n_pred, p_gt - p_pred)|
    pred_offsets = -np.sum(pred_p * pred_n, axis=1, keepdims=True)  # (P, 1)
    abs_dists = np.abs(pred_n @ gt_p.T + pred_offsets)  # (P, K)

    # Guard against zero-norm or non-finite normals/points
    pred_valid_norm = pred_finite[:, None] & (
        np.linalg.norm(pred_n, axis=1, keepdims=True) > 1e-8
    )
    gt_valid_norm = gt_finite[None, :] & (
        np.linalg.norm(gt_n, axis=1, keepdims=True).T > 1e-8
    )

    valid_match = (
        pred_valid_norm
        & gt_valid_norm
        & (cos_dists < theta_cos)
        & (abs_dists < dist_thresh)
    )

    # 5. Greedy 1-to-1 matching in descending confidence order
    matched_gt = np.zeros(k_gt, dtype=bool)
    match_seq = np.zeros(p_count, dtype=np.int8)
    tp_angles: list[float] = []
    tp_dists: list[float] = []
    tp_dists_rel: list[float] = []

    for pred_idx in range(p_count):
        candidates = np.flatnonzero(valid_match[pred_idx] & (~matched_gt))
        if candidates.size == 0:
            continue

        if matching_mode == "first" or candidates.size == 1:
            gt_idx = int(candidates[0])
        else:
            # Closest valid GT: minimize angular error, tie-break by distance, then index
            cand_angles = cos_dists[pred_idx, candidates]
            cand_dists = abs_dists[pred_idx, candidates]
            best_pos = int(np.lexsort((candidates, cand_dists, cand_angles))[0])
            gt_idx = int(candidates[best_pos])

        matched_gt[gt_idx] = True
        match_seq[pred_idx] = 1
        tp_angles.append(float(angle_errors_deg[pred_idx, gt_idx]))
        d_abs = float(abs_dists[pred_idx, gt_idx])
        tp_dists.append(d_abs)
        tp_dists_rel.append(d_abs / bbox_diag if bbox_diag > 0.0 else 0.0)

    # 6. Ranking & per-shape detection metrics
    tp = int(match_seq.sum())
    fp = p_count - tp
    fn = k_gt - tp

    ap_sum = 0.0
    phc = 0.0
    relevant = 0
    recalls: list[float] = []
    precisions: list[float] = []

    for rank_idx in range(p_count):
        if match_seq[rank_idx] == 1:
            if rank_idx == 0:
                phc = 1.0
            relevant += 1
            prec_at_k = relevant / (rank_idx + 1)
            rec_at_k = relevant / k_gt
            ap_sum += prec_at_k
            recalls.append(rec_at_k)
            precisions.append(prec_at_k)

    ap_symmetria = (ap_sum / tp) if tp > 0 else 0.0
    ap_standard = ap_sum / k_gt
    shape_precision = tp / p_count
    shape_recall = tp / k_gt
    shape_f1 = (
        (2.0 * shape_precision * shape_recall) / (shape_precision + shape_recall)
        if (shape_precision + shape_recall) > 0.0
        else 0.0
    )
    exact_match = (tp == k_gt) and (fp == 0)
    pr_11pt = interpolate_pr_curve_11pt(recalls, precisions)

    return ShapeEvalRecord(
        shape_id=shape_id,
        category=category,
        perturbation=perturbation,
        k_gt=k_gt,
        n_pred=p_count,
        tp=tp,
        fp=fp,
        fn=fn,
        ap_symmetria=float(ap_symmetria),
        ap_standard=float(ap_standard),
        phc=float(phc),
        shape_precision=float(shape_precision),
        shape_recall=float(shape_recall),
        shape_f1=float(shape_f1),
        exact_match=exact_match,
        bbox_diag=bbox_diag,
        tp_angle_errors_deg=tuple(tp_angles),
        tp_dist_errors=tuple(tp_dists),
        tp_dist_errors_rel=tuple(tp_dists_rel),
        pr_11pt=pr_11pt,
    )


def _round_opt(val: float | None, digits: int = 6) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


def aggregate_group(records: Sequence[ShapeEvalRecord]) -> dict[str, Any]:
    """Aggregate a collection of ShapeEvalRecord objects into paper-ready metrics."""
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "total_gt_planes": 0,
            "total_pred_planes": 0,
            "total_tp": 0,
            "total_fp": 0,
            "total_fn": 0,
            "mAP_symmetria": 0.0,
            "mAP_standard": 0.0,
            "PHC": 0.0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "fp_per_shape": 0.0,
            "pred_per_shape": 0.0,
            "gt_per_shape": 0.0,
            "macro_precision_per_shape": 0.0,
            "macro_recall_per_shape": 0.0,
            "macro_f1_per_shape": 0.0,
            "exact_match_rate": 0.0,
            "mae_deg_micro": None,
            "median_angle_deg_micro": None,
            "mae_deg_macro": None,
            "mean_dist_err_micro": None,
            "mean_dist_err_rel_diag_micro": None,
            "pr_curve_11pt": {
                "recall": [round(float(x), 4) for x in np.linspace(0.0, 1.0, 11)],
                "precision": [0.0] * 11,
            },
        }

    total_gt = sum(r.k_gt for r in records)
    total_pred = sum(r.n_pred for r in records)
    total_tp = sum(r.tp for r in records)
    total_fp = sum(r.fp for r in records)
    total_fn = sum(r.fn for r in records)

    map_sym = float(np.mean([r.ap_symmetria for r in records]))
    map_std = float(np.mean([r.ap_standard for r in records]))
    phc = float(np.mean([r.phc for r in records]))

    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        (2.0 * micro_prec * micro_rec) / (micro_prec + micro_rec)
        if (micro_prec + micro_rec) > 0.0
        else 0.0
    )

    macro_prec = float(np.mean([r.shape_precision for r in records]))
    macro_rec = float(np.mean([r.shape_recall for r in records]))
    macro_f1 = float(np.mean([r.shape_f1 for r in records]))
    exact_match_rate = float(np.mean([1.0 if r.exact_match else 0.0 for r in records]))

    # Micro geometric errors (pooled over every TP plane; 0.0° TPs are preserved!)
    all_angles = [a for r in records for a in r.tp_angle_errors_deg]
    all_dists = [d for r in records for d in r.tp_dist_errors]
    all_dists_rel = [d for r in records for d in r.tp_dist_errors_rel]

    mae_deg_micro = float(np.mean(all_angles)) if all_angles else None
    median_angle_deg_micro = float(np.median(all_angles)) if all_angles else None
    mean_dist_err_micro = float(np.mean(all_dists)) if all_dists else None
    mean_dist_err_rel_diag_micro = float(np.mean(all_dists_rel)) if all_dists_rel else None

    # Macro angular error (over shapes with TP >= 1, never filtering by MAE > 0)
    shape_maes = [r.shape_mae_deg for r in records if r.shape_mae_deg is not None]
    mae_deg_macro = float(np.mean(shape_maes)) if shape_maes else None

    # Average PR-11 over shapes with K > 0 so K=0 categories don't depress the PR curve
    pr_rows = [r.pr_11pt for r in records if r.k_gt > 0]
    pr_mean = np.mean(pr_rows, axis=0) if pr_rows else np.zeros(11, dtype=np.float64)

    return {
        "count": n,
        "total_gt_planes": total_gt,
        "total_pred_planes": total_pred,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "mAP_symmetria": _round_opt(map_sym),
        "mAP_standard": _round_opt(map_std),
        "PHC": _round_opt(phc),
        "micro_precision": _round_opt(micro_prec),
        "micro_recall": _round_opt(micro_rec),
        "micro_f1": _round_opt(micro_f1),
        "fp_per_shape": _round_opt(total_fp / n),
        "pred_per_shape": _round_opt(total_pred / n),
        "gt_per_shape": _round_opt(total_gt / n),
        "macro_precision_per_shape": _round_opt(macro_prec),
        "macro_recall_per_shape": _round_opt(macro_rec),
        "macro_f1_per_shape": _round_opt(macro_f1),
        "exact_match_rate": _round_opt(exact_match_rate),
        "mae_deg_micro": _round_opt(mae_deg_micro),
        "median_angle_deg_micro": _round_opt(median_angle_deg_micro),
        "mae_deg_macro": _round_opt(mae_deg_macro),
        "mean_dist_err_micro": _round_opt(mean_dist_err_micro),
        "mean_dist_err_rel_diag_micro": _round_opt(mean_dist_err_rel_diag_micro),
        "pr_curve_11pt": {
            "recall": [round(float(x), 4) for x in np.linspace(0.0, 1.0, 11)],
            "precision": [round(float(x), 6) for x in pr_mean],
        },
    }


def aggregate_results(
    records: Sequence[ShapeEvalRecord],
    *,
    exclude_categories: Iterable[str] = DEFAULT_EXCLUDED_CATEGORIES,
) -> dict[str, Any]:
    """Build complete structured evaluation summaries in a single pass from shape records."""
    excluded_norm = {c.strip().casefold() for c in exclude_categories if c.strip()}

    by_cat: dict[str, list[ShapeEvalRecord]] = defaultdict(list)
    by_k: dict[int, list[ShapeEvalRecord]] = defaultdict(list)
    by_pert: dict[str, list[ShapeEvalRecord]] = defaultdict(list)
    filtered_records: list[ShapeEvalRecord] = []
    excluded_present: set[str] = set()
    included_present: set[str] = set()

    for rec in records:
        by_cat[rec.category].append(rec)
        by_k[rec.k_gt].append(rec)
        by_pert[rec.perturbation].append(rec)
        if rec.category.strip().casefold() in excluded_norm:
            excluded_present.add(rec.category)
        else:
            filtered_records.append(rec)
            included_present.add(rec.category)

    by_k_bucket: dict[str, Any] = {}
    for bucket_name, predicate in K_BUCKETS:
        bucket_recs = [r for r in records if predicate(r.k_gt)]
        if bucket_recs:
            by_k_bucket[bucket_name] = aggregate_group(bucket_recs)

    # Filtered by_k / by_perturbation are also useful; by_k already separates K=0 cleanly.
    result: dict[str, Any] = {
        "all": aggregate_group(records),
        "filtered": {
            "excluded_categories_requested": sorted(excluded_norm),
            "excluded_categories_present": sorted(excluded_present),
            "included_categories": sorted(included_present),
            "excluded_count": len(records) - len(filtered_records),
            **aggregate_group(filtered_records),
        },
        "by_category": {
            cat: aggregate_group(by_cat[cat]) for cat in sorted(by_cat.keys())
        },
        "by_k": {str(k): aggregate_group(by_k[k]) for k in sorted(by_k.keys())},
        "by_k_bucket": by_k_bucket,
    }

    # Include perturbation breakdown when meaningful perturbations exist
    pert_keys = sorted(by_pert.keys())
    if len(pert_keys) > 1 or (len(pert_keys) == 1 and pert_keys[0] != "unknown"):
        result["by_perturbation"] = {
            pert: aggregate_group(by_pert[pert]) for pert in pert_keys
        }
    else:
        result["by_perturbation"] = {}

    return result
