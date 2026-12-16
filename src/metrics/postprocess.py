"""Candidate consolidation / post-processing for symmetry plane predictions.

Deliberately kept pure NumPy + scikit-learn (no top-level PyTorch import) so
CPU worker processes spawned via ProcessPoolExecutor stay fast and lightweight.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN

from src.metrics.core import ShapeEvalRecord, evaluate_shape


VALID_POSTPROCESS_MODES = ("dbscan", "none")
VALID_CLUSTER_REPS = ("max_conf", "mean", "medoid")
VALID_DBSCAN_BACKENDS = ("veronese_ball_tree", "veronese_kd_tree", "precomputed")


@dataclass(frozen=True)
class PostprocessConfig:
    mode: str = "dbscan"
    conf_threshold: float = 0.9
    dbscan_eps: float = 0.015
    dbscan_min_samples: int = 10
    cluster_rep: str = "max_conf"
    dbscan_backend: str = "veronese_ball_tree"
    normalize_normals_before_dbscan: bool = False

    def __post_init__(self) -> None:
        if self.mode not in VALID_POSTPROCESS_MODES:
            raise ValueError(
                f"Invalid postprocess mode={self.mode!r}; expected one of {VALID_POSTPROCESS_MODES}."
            )
        if self.cluster_rep not in VALID_CLUSTER_REPS:
            raise ValueError(
                f"Invalid cluster_rep={self.cluster_rep!r}; expected one of {VALID_CLUSTER_REPS}."
            )
        if self.dbscan_backend not in VALID_DBSCAN_BACKENDS:
            raise ValueError(
                f"Invalid dbscan_backend={self.dbscan_backend!r}; expected one of {VALID_DBSCAN_BACKENDS}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "conf_threshold": self.conf_threshold,
            "dbscan_eps": self.dbscan_eps,
            "dbscan_min_samples": self.dbscan_min_samples,
            "cluster_rep": self.cluster_rep,
            "dbscan_backend": self.dbscan_backend,
            "normalize_normals_before_dbscan": self.normalize_normals_before_dbscan,
        }


def init_cpu_worker() -> None:
    """Prevent BLAS/OpenMP oversubscription inside ProcessPoolExecutor workers."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"


def _select_cluster_representative(
    cluster_normals: np.ndarray,
    cluster_confs: np.ndarray,
    cluster_centers: np.ndarray,
    cluster_rep: str,
    cluster_dist_submatrix: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Select representative (normal[3], conf, center[3]) for a DBSCAN cluster."""
    if cluster_rep == "max_conf" or cluster_normals.shape[0] == 1:
        best_idx = int(np.argmax(cluster_confs))
        return (
            cluster_normals[best_idx],
            float(cluster_confs[best_idx]),
            cluster_centers[best_idx],
        )

    if cluster_rep == "mean":
        # Align all cluster normals to the hemisphere of the highest-confidence member.
        ref_idx = int(np.argmax(cluster_confs))
        ref_normal = cluster_normals[ref_idx]
        signs = np.where((cluster_normals @ ref_normal) >= 0.0, 1.0, -1.0).astype(
            cluster_normals.dtype
        )
        aligned_normals = cluster_normals * signs[:, None]
        mean_normal = aligned_normals.mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(mean_normal))
        if norm > 1e-8:
            mean_normal = mean_normal / norm
        else:
            mean_normal = ref_normal.astype(np.float64)
        mean_center = cluster_centers.mean(axis=0, dtype=np.float64)
        # Preserve cluster peak confidence for consistent ranking against max_conf.
        peak_conf = float(np.max(cluster_confs))
        return (
            mean_normal.astype(np.float32),
            peak_conf,
            mean_center.astype(np.float32),
        )

    if cluster_rep == "medoid":
        if cluster_dist_submatrix is not None:
            dist_sum = cluster_dist_submatrix.sum(axis=1)
        else:
            dots = np.abs(cluster_normals @ cluster_normals.T)
            np.clip(dots, 0.0, 1.0, out=dots)
            dist_sum = (1.0 - dots).sum(axis=1)
        medoid_idx = int(np.argmin(dist_sum))
        return (
            cluster_normals[medoid_idx],
            float(cluster_confs[medoid_idx]),
            cluster_centers[medoid_idx],
        )

    raise ValueError(f"Unsupported cluster_rep={cluster_rep!r}")


def _veronese_r6_embedding(normals: np.ndarray) -> np.ndarray:
    """Exact antipodal-invariant Veronese embedding u -> phi(u) in R^6.

    For any unit vectors u, v in R^3:
        ||phi(u) - phi(v)||_2^2 = 2 * (1 - (u · v)^2) = 4*t - 2*t^2
    where t = 1 - |u · v| in [0, 1]. Because 4*t - 2*t^2 is strictly increasing
    on [0, 1], Euclidean ball queries of radius sqrt(4*eps - 2*eps^2) in R^6 are
    100% mathematically equivalent to cosine distance 1 - |u · v| <= eps, with
    no antipodal seam and O(C log C) BallTree/KDTree complexity.
    """
    n = np.asarray(normals, dtype=np.float64)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(norms, 1e-12)
    s2 = math.sqrt(2.0)
    phi = np.empty((n.shape[0], 6), dtype=np.float64)
    phi[:, 0] = n[:, 0] * n[:, 0]
    phi[:, 1] = n[:, 1] * n[:, 1]
    phi[:, 2] = n[:, 2] * n[:, 2]
    phi[:, 3] = s2 * n[:, 0] * n[:, 1]
    phi[:, 4] = s2 * n[:, 0] * n[:, 2]
    phi[:, 5] = s2 * n[:, 1] * n[:, 2]
    return phi


def consolidate_candidates_dbscan(
    valid_normals: np.ndarray,
    valid_confs: np.ndarray,
    valid_centers: np.ndarray,
    *,
    eps: float = 0.015,
    min_samples: int = 10,
    cluster_rep: str = "max_conf",
    dbscan_backend: str = "veronese_ball_tree",
    normalize_normals: bool = False,
) -> np.ndarray:
    """Cluster filtered dense candidates with exact cosine DBSCAN into (P, 7) planes.

    Inputs must already be filtered by confidence (shape (C, 3), (C,), (C, 3)).
    Returns float32 array of shape (P, 7): [nx, ny, nz, px, py, pz, conf].
    """
    n_cand = int(valid_normals.shape[0])
    if n_cand == 0 or n_cand < min_samples:
        return np.empty((0, 7), dtype=np.float32)

    if eps <= 0.0:
        raise ValueError(f"dbscan eps must be > 0, got {eps}")

    normals = np.asarray(valid_normals, dtype=np.float32)
    confs = np.asarray(valid_confs, dtype=np.float32)
    centers = np.asarray(valid_centers, dtype=np.float32)

    # Drop zero-norm or non-finite normal candidates so they cannot collapse to 0 in R^6
    finite_mask = np.all(np.isfinite(normals), axis=1) & np.isfinite(confs)
    norms = np.zeros((normals.shape[0], 1), dtype=np.float32)
    if np.any(finite_mask):
        norms[finite_mask] = np.linalg.norm(
            normals[finite_mask], axis=1, keepdims=True
        )
    valid_norm_mask = finite_mask & (norms[:, 0] > np.float32(1e-8))
    if not np.all(valid_norm_mask):
        normals = normals[valid_norm_mask]
        confs = confs[valid_norm_mask]
        centers = centers[valid_norm_mask]
        norms = norms[valid_norm_mask]

    if normals.shape[0] < min_samples:
        return np.empty((0, 7), dtype=np.float32)

    if normalize_normals:
        normals = normals / norms

    dist_matrix: np.ndarray | None = None
    if dbscan_backend in ("veronese_ball_tree", "veronese_kd_tree"):
        eps_clamped = min(max(float(eps), 0.0), 1.0)
        eps_r6 = math.sqrt(4.0 * eps_clamped - 2.0 * eps_clamped * eps_clamped)
        phi = _veronese_r6_embedding(normals)
        algo = "ball_tree" if dbscan_backend == "veronese_ball_tree" else "kd_tree"
        labels = DBSCAN(
            eps=eps_r6,
            min_samples=min_samples,
            metric="euclidean",
            algorithm=algo,
            n_jobs=1,
        ).fit_predict(phi)
    elif dbscan_backend == "precomputed":
        # Legacy O(C^2) dense cosine distance matrix: 1 - |N @ N.T|
        dist_matrix = normals @ normals.T
        np.abs(dist_matrix, out=dist_matrix)
        np.clip(dist_matrix, np.float32(0.0), np.float32(1.0), out=dist_matrix)
        np.subtract(np.float32(1.0), dist_matrix, out=dist_matrix)
        labels = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="precomputed",
            n_jobs=1,
        ).fit_predict(dist_matrix)
    else:
        raise ValueError(
            f"Unsupported dbscan_backend={dbscan_backend!r}; expected one of {VALID_DBSCAN_BACKENDS}."
        )

    unique_labels = [int(lbl) for lbl in np.unique(labels) if lbl != -1]
    if not unique_labels:
        return np.empty((0, 7), dtype=np.float32)

    planes = np.empty((len(unique_labels), 7), dtype=np.float32)
    for out_idx, lbl in enumerate(unique_labels):
        cluster_idx = np.flatnonzero(labels == lbl)
        sub_dist = (
            dist_matrix[np.ix_(cluster_idx, cluster_idx)]
            if (cluster_rep == "medoid" and dist_matrix is not None)
            else None
        )
        rep_n, rep_c, rep_p = _select_cluster_representative(
            normals[cluster_idx],
            confs[cluster_idx],
            centers[cluster_idx],
            cluster_rep=cluster_rep,
            cluster_dist_submatrix=sub_dist,
        )
        planes[out_idx, 0:3] = rep_n
        planes[out_idx, 3:6] = rep_p
        planes[out_idx, 6] = rep_c

    return planes


def consolidate_candidates_none(
    valid_normals: np.ndarray,
    valid_confs: np.ndarray,
    valid_centers: np.ndarray,
) -> np.ndarray:
    """Pack already-filtered candidates into (C, 7) without clustering."""
    n_cand = int(valid_normals.shape[0])
    if n_cand == 0:
        return np.empty((0, 7), dtype=np.float32)
    planes = np.empty((n_cand, 7), dtype=np.float32)
    planes[:, 0:3] = np.asarray(valid_normals, dtype=np.float32)
    planes[:, 3:6] = np.asarray(valid_centers, dtype=np.float32)
    planes[:, 6] = np.asarray(valid_confs, dtype=np.float32)
    return planes


def process_dense_shape_task(
    payload: tuple[
        str,
        str,
        str,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
        dict[str, Any],
        bool,
    ],
) -> tuple[ShapeEvalRecord, np.ndarray | None, float, float, int]:
    """Top-level worker function: consolidate dense candidates + evaluate one shape."""
    (
        shape_id,
        category,
        perturbation,
        points,
        gt_planes,
        valid_normals,
        valid_confs,
        valid_centers,
        post_kwargs,
        eval_kwargs,
        return_planes,
    ) = payload

    t0 = time.perf_counter()
    if post_kwargs["mode"] == "dbscan":
        pred_planes = consolidate_candidates_dbscan(
            valid_normals,
            valid_confs,
            valid_centers,
            eps=post_kwargs["dbscan_eps"],
            min_samples=post_kwargs["dbscan_min_samples"],
            cluster_rep=post_kwargs["cluster_rep"],
            dbscan_backend=post_kwargs.get("dbscan_backend", "veronese_ball_tree"),
            normalize_normals=post_kwargs["normalize_normals_before_dbscan"],
        )
    else:
        pred_planes = consolidate_candidates_none(
            valid_normals, valid_confs, valid_centers
        )
    post_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    record = evaluate_shape(
        points,
        pred_planes,
        gt_planes,
        shape_id=shape_id,
        category=category,
        perturbation=perturbation,
        **eval_kwargs,
    )
    eval_s = time.perf_counter() - t1

    return (
        record,
        pred_planes if return_planes else None,
        post_s,
        eval_s,
        int(pred_planes.shape[0]),
    )


def process_dense_chunk_task(
    chunk: list[
        tuple[
            str,
            str,
            str,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            dict[str, Any],
            dict[str, Any],
            bool,
        ]
    ],
) -> list[tuple[ShapeEvalRecord, np.ndarray | None, float, float, int]]:
    """Process a small chunk of shapes per IPC dispatch to amortize pickling overhead."""
    return [process_dense_shape_task(item) for item in chunk]
