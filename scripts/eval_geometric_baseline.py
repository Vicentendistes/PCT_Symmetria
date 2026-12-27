"""Leak-free geometric baseline (Fibonacci multi-start + reflective ICP) and network hybrid.

Pure CPU (NumPy + SciPy + h5py; no PyTorch/sklearn required). All hyperparameters are frozen
strictly on ``valid.h5`` and applied unchanged to ``test.h5`` / transfer splits, emitting standard
CSR ``predictions.npz`` files scored by ``python -m src.metrics.evaluate --model-type external
--strict-external --epsilon-rate 0.01 --matching-mode closest``.

Subcommands:
    propose     Run the training-free geometric detector and save ``raw_candidates.npz``.
    refine-net  Apply closed-form reflective ICP to a saved network ``predictions.npz``.
    calibrate   Freeze threshold(s) strictly on ``valid.h5`` (refuses ``test.h5``/``train.h5``).
    apply       Apply a frozen JSON config (zero fitting) to emit ``predictions.npz``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]

DEFAULT_GEOM_THRESHOLDS: tuple[float, ...] = (
    0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.50, 1.80, 2.00, 3.00,
)
DEFAULT_HYBRID_DELTAS: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
DEFAULT_HYBRID_THRESHOLDS: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 1.00, 1.20)


def _load_metrics_core():
    """Load pure-NumPy ``src/metrics/core.py`` without pulling PyTorch or sklearn."""
    core_path = REPO / "src" / "metrics" / "core.py"
    spec = importlib.util.spec_from_file_location("_pct_metrics_core_geom", core_path)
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
        raise ValueError(f"Refusing to run evaluation/calibration on training split: {dataset_path}")


def require_valid_split(dataset_path: Path) -> None:
    split = infer_split(dataset_path)
    if split != "valid":
        raise ValueError(
            f"Calibration is strictly restricted to valid.h5 (got split={split!r} from {dataset_path})."
        )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fibonacci_hemisphere(n: int = 300) -> np.ndarray:
    """Deterministic unit directions on the upper hemisphere."""
    i = np.arange(n, dtype=np.float64) + 0.5
    z = i / n
    phi = math.pi * (1.0 + math.sqrt(5.0)) * i
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


DIRS_300 = fibonacci_hemisphere(300)


def reflective_icp(
    points: np.ndarray,
    tree: cKDTree,
    normal: np.ndarray,
    point_on_plane: np.ndarray,
    *,
    iters: int = 20,
    keep: float = 0.95,
    max_angle_deg: float = 6.0,
) -> tuple[np.ndarray, float, float, float]:
    """Closed-form trimmed reflective ICP. Uses only the point cloud (never GT)."""
    P = np.asarray(points, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / (float(np.linalg.norm(n)) + 1e-12)
    d = float(n @ np.asarray(point_on_plane, dtype=np.float64))
    n0, d0 = n.copy(), d
    k_trim = max(1, int(keep * len(P)))

    def _resid(nv: np.ndarray, dv: float) -> tuple[np.ndarray, np.ndarray]:
        reflected = P - 2.0 * ((P @ nv) - dv)[:, None] * nv[None, :]
        dist, idx = tree.query(reflected, workers=1)
        return dist, idx

    dist, idx = _resid(n, d)
    r0 = float(np.partition(dist, k_trim - 1)[:k_trim].mean())
    best = (r0, n.copy(), d)

    for _ in range(iters):
        thr = float(np.quantile(dist, keep))
        mask = dist <= thr
        if int(np.count_nonzero(mask)) < 3:
            break
        p = P[mask]
        q = P[idx[mask]]
        pm, qm = p.mean(axis=0), q.mean(axis=0)
        C = (p - pm).T @ (q - qm)
        C = 0.5 * (C + C.T)
        _, V = np.linalg.eigh(C)
        k = int(np.argmax(np.abs(V.T @ n)))
        n2 = V[:, k]
        if float(n2 @ n) < 0.0:
            n2 = -n2
        d2 = float(n2 @ (0.5 * (pm + qm)))
        change = 1.0 - abs(float(n2 @ n))
        n, d = n2, d2
        dist, idx = _resid(n, d)
        r = float(np.partition(dist, k_trim - 1)[:k_trim].mean())
        if r < best[0]:
            best = (r, n.copy(), d)
        if change < 1e-10:
            break

    r_best, n_best, d_best = best
    if max_angle_deg is not None:
        ang = math.degrees(math.acos(min(1.0, abs(float(n_best @ n0)))))
        if ang > max_angle_deg:
            return n0, d0, r0, r0
    return n_best, d_best, r0, r_best


def propose_shape_planes(
    points: np.ndarray,
    *,
    num_dirs: int = 300,
    probe_points: int = 200,
    seed_nms_deg: float = 12.0,
    top_seeds: int = 12,
    icp_chains: int = 3,
    icp_iters: int = 15,
    icp_keep: float = 0.95,
    merge_deg: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return ``(planes (M,7), residuals (M,), nn_mean, latency_s)`` for one point cloud."""
    t0 = time.perf_counter()
    P = np.asarray(points, dtype=np.float64)
    tree = cKDTree(P)
    centroid = P.mean(axis=0)
    nn_mean = float(tree.query(P, k=2, workers=1)[0][:, 1].mean())
    nn_safe = max(nn_mean, 1e-12)

    dirs = DIRS_300 if num_dirs == 300 else fibonacci_hemisphere(num_dirs)
    rng = np.random.default_rng(0)
    n_probe = min(probe_points, len(P))
    Q = P[rng.choice(len(P), n_probe, replace=False)]
    h = (Q - centroid) @ dirs.T
    R = Q[:, None, :] - 2.0 * h[:, :, None] * dirs[None, :, :]
    d_mean = tree.query(R.reshape(-1, 3), workers=1)[0].reshape(n_probe, -1).mean(axis=0)

    cos_seed = math.cos(math.radians(seed_nms_deg))
    seeds: list[int] = []
    for j in np.argsort(d_mean):
        idx = int(j)
        if all(abs(float(dirs[idx] @ dirs[k])) < cos_seed for k in seeds):
            seeds.append(idx)
            if len(seeds) >= top_seeds:
                break

    candidates: list[tuple[float, np.ndarray, float]] = []
    for j in seeds:
        n = dirs[j].copy()
        c = n * float(n @ centroid)
        r = float("inf")
        d_val = float(n @ centroid)
        for _ in range(icp_chains):
            n, d_val, _, r = reflective_icp(
                P, tree, n, c, iters=icp_iters, keep=icp_keep, max_angle_deg=6.0
            )
            c = n * d_val
        candidates.append((r / nn_safe, n, d_val))

    candidates.sort(key=lambda item: item[0])
    cos_merge = math.cos(math.radians(merge_deg))
    kept: list[tuple[float, np.ndarray, float]] = []
    for res_norm, n, d_val in candidates:
        if all(abs(float(n @ k[1])) < cos_merge for k in kept):
            kept.append((res_norm, n, d_val))

    if kept:
        planes = np.asarray(
            [[*n, *(n * d_val), 1.0 / (1.0 + max(res_norm, 0.0))] for res_norm, n, d_val in kept],
            dtype=np.float32,
        )
        residuals = np.asarray([res_norm for res_norm, _, _ in kept], dtype=np.float32)
    else:
        planes = np.empty((0, 7), dtype=np.float32)
        residuals = np.empty((0,), dtype=np.float32)
    return planes, residuals, nn_mean, time.perf_counter() - t0


def refine_network_shape(
    points: np.ndarray,
    net_planes: np.ndarray,
    *,
    icp_iters: int = 20,
    icp_keep: float = 0.95,
    max_angle_deg: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Refine existing network predictions on one shape with closed-form reflective ICP."""
    t0 = time.perf_counter()
    P = np.asarray(points, dtype=np.float64)
    arr = np.asarray(net_planes, dtype=np.float64).reshape(-1, 7) if len(net_planes) else np.empty((0, 7))
    tree = cKDTree(P)
    nn_mean = float(tree.query(P, k=2, workers=1)[0][:, 1].mean())
    nn_safe = max(nn_mean, 1e-12)

    if len(arr) == 0:
        return np.empty((0, 7), dtype=np.float32), np.empty((0,), dtype=np.float32), nn_mean, time.perf_counter() - t0

    out_planes = []
    out_res = []
    for row in arr:
        n, d_val, _, r = reflective_icp(
            P, tree, row[:3], row[3:6], iters=icp_iters, keep=icp_keep, max_angle_deg=max_angle_deg
        )
        res_norm = r / nn_safe
        out_planes.append([*n, *(n * d_val), float(row[6])])
        out_res.append(res_norm)
    return (
        np.asarray(out_planes, dtype=np.float32),
        np.asarray(out_res, dtype=np.float32),
        nn_mean,
        time.perf_counter() - t0,
    )


def save_predictions_npz(
    output_path: Path,
    shape_ids: list[str],
    planes_list: list[np.ndarray],
    postprocess_params: dict[str, Any] | None = None,
) -> Path:
    """Write standard CSR ``predictions.npz`` compatible with ``src.metrics.adapters``."""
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
    planes_list: list[np.ndarray],
    residuals_list: list[np.ndarray],
    nn_means: list[float],
    latencies: list[float],
    meta: dict[str, Any],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(len(shape_ids) + 1, dtype=np.int64)
    p_chunks: list[np.ndarray] = []
    r_chunks: list[np.ndarray] = []
    cursor = 0
    for i, (pl, res) in enumerate(zip(planes_list, residuals_list)):
        pa = np.asarray(pl, dtype=np.float32)
        pa = np.empty((0, 7), dtype=np.float32) if pa.size == 0 else pa.reshape(-1, 7)
        ra = np.asarray(res, dtype=np.float32).reshape(-1)
        assert len(pa) == len(ra)
        p_chunks.append(pa)
        r_chunks.append(ra)
        cursor += len(pa)
        offsets[i + 1] = cursor
    flat_p = np.concatenate(p_chunks, axis=0) if p_chunks and cursor > 0 else np.empty((0, 7), dtype=np.float32)
    flat_r = np.concatenate(r_chunks, axis=0) if r_chunks and cursor > 0 else np.empty((0,), dtype=np.float32)
    np.savez_compressed(
        output_path,
        shape_ids=np.asarray(shape_ids, dtype=str),
        planes=flat_p,
        residuals=flat_r,
        offsets=offsets,
        nn_means=np.asarray(nn_means, dtype=np.float32),
        latencies_s=np.asarray(latencies, dtype=np.float32),
        meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    return output_path


def load_raw_candidates(path: Path) -> tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        shape_ids = [str(s) for s in z["shape_ids"].tolist()]
        planes = np.asarray(z["planes"], dtype=np.float64)
        residuals = np.asarray(z["residuals"], dtype=np.float64)
        offsets = np.asarray(z["offsets"], dtype=np.int64)
        meta = json.loads(str(z["meta_json"].item())) if "meta_json" in z.files else {}
    by_id = {
        sid: (planes[offsets[i] : offsets[i + 1]], residuals[offsets[i] : offsets[i + 1]])
        for i, sid in enumerate(shape_ids)
    }
    return shape_ids, by_id, meta


def load_external_predictions_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        shape_ids = [str(s) for s in z["shape_ids"].tolist()]
        planes = np.asarray(z["planes"], dtype=np.float64)
        offsets = np.asarray(z["offsets"], dtype=np.int64)
    return {sid: planes[offsets[i] : offsets[i + 1]] for i, sid in enumerate(shape_ids)}


def combine_candidates(
    geom_planes: np.ndarray,
    geom_res: np.ndarray,
    net_planes: np.ndarray | None,
    net_res: np.ndarray | None,
    *,
    delta: float,
    threshold: float,
    merge_deg: float = 3.0,
) -> np.ndarray:
    """Merge geometric and (optional) refined network proposals with frozen ``(delta, threshold)``."""
    entries: list[tuple[float, np.ndarray]] = []
    if net_planes is not None and net_res is not None:
        for pl, res in zip(net_planes, net_res):
            eff = float(res) - delta
            entries.append((eff, pl[:6]))
    for pl, res in zip(geom_planes, geom_res):
        entries.append((float(res), pl[:6]))

    entries.sort(key=lambda item: item[0])
    cos_merge = math.cos(math.radians(merge_deg))
    kept: list[list[float]] = []
    kept_normals: list[np.ndarray] = []
    for eff, p6 in entries:
        if eff >= threshold:
            break
        n = p6[:3]
        norm = float(np.linalg.norm(n))
        if norm <= 1e-12:
            continue
        n = n / norm
        if all(abs(float(n @ kn)) < cos_merge for kn in kept_normals):
            kept_normals.append(n)
            # Monotonically decreasing positive confidence for standard AP ranking.
            conf = 1.0 / (1.0 + max(eff + delta, 0.0))
            kept.append([float(n[0]), float(n[1]), float(n[2]), float(p6[3]), float(p6[4]), float(p6[5]), conf])
    return np.asarray(kept, dtype=np.float32) if kept else np.empty((0, 7), dtype=np.float32)


def _select_shape_ids(h5_path: Path, max_shapes: int | None, subset_seed: int) -> list[str]:
    with h5py.File(h5_path, "r") as fh:
        ids = sorted(fh.keys())
    if max_shapes is not None and max_shapes < len(ids):
        idx = np.sort(np.random.default_rng(subset_seed).choice(len(ids), max_shapes, replace=False))
        ids = [ids[int(i)] for i in idx]
    return ids


def _propose_worker(task: tuple[str, np.ndarray]) -> tuple[str, np.ndarray, np.ndarray, float, float]:
    sid, pts = task
    pl, res, nn_mean, dt = propose_shape_planes(pts)
    return sid, pl, res, nn_mean, dt


def _refine_worker(task: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, np.ndarray, float, float]:
    sid, pts, net_pl = task
    pl, res, nn_mean, dt = refine_network_shape(pts, net_pl)
    return sid, pl, res, nn_mean, dt


def cmd_propose(args: argparse.Namespace) -> int:
    ds = args.dataset.expanduser().resolve()
    refuse_train_split(ds)
    shape_ids = _select_shape_ids(ds, args.max_shapes, args.subset_seed)
    tasks: list[tuple[str, np.ndarray]] = []
    with h5py.File(ds, "r") as fh:
        for sid in shape_ids:
            tasks.append((sid, np.asarray(fh[sid]["points"], dtype=np.float64)))

    t0 = time.perf_counter()
    if args.workers <= 1:
        results = [_propose_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_propose_worker, tasks, chunksize=8))
    wall_s = time.perf_counter() - t0

    out_dir = args.output_dir.expanduser().resolve()
    meta = {
        "method": "geometric_fibonacci_icp",
        "dataset_path": str(ds),
        "split": infer_split(ds),
        "num_shapes": len(shape_ids),
        "max_shapes": args.max_shapes,
        "subset_seed": args.subset_seed,
        "num_dirs": 300,
        "probe_points": 200,
        "seed_nms_deg": 12.0,
        "top_seeds": 12,
        "icp_chains": 3,
        "icp_iters": 15,
        "icp_keep": 0.95,
        "merge_deg": 3.0,
        "wall_s": round(wall_s, 3),
        "median_shape_s": round(float(np.median([r[4] for r in results])), 4) if results else 0.0,
    }
    raw_path = save_raw_candidates(
        out_dir / "raw_candidates.npz",
        [r[0] for r in results],
        [r[1] for r in results],
        [r[2] for r in results],
        [r[3] for r in results],
        [r[4] for r in results],
        meta,
    )
    (out_dir / "propose_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} shapes to {raw_path} in {wall_s:.1f}s (median {meta['median_shape_s']}s/shape)")
    return 0


def cmd_refine_net(args: argparse.Namespace) -> int:
    ds = args.dataset.expanduser().resolve()
    refuse_train_split(ds)
    pred_path = args.predictions.expanduser().resolve()
    net_by_id = load_external_predictions_npz(pred_path)
    shape_ids = _select_shape_ids(ds, args.max_shapes, args.subset_seed)
    missing = [sid for sid in shape_ids if sid not in net_by_id]
    if missing:
        raise ValueError(f"Missing {len(missing)} shape_ids in {pred_path}, e.g. {missing[:3]}")

    tasks: list[tuple[str, np.ndarray, np.ndarray]] = []
    with h5py.File(ds, "r") as fh:
        for sid in shape_ids:
            tasks.append((sid, np.asarray(fh[sid]["points"], dtype=np.float64), net_by_id[sid]))

    t0 = time.perf_counter()
    if args.workers <= 1:
        results = [_refine_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_refine_worker, tasks, chunksize=16))
    wall_s = time.perf_counter() - t0

    out_dir = args.output_dir.expanduser().resolve()
    meta = {
        "method": "network_reflective_icp",
        "dataset_path": str(ds),
        "split": infer_split(ds),
        "source_predictions_path": str(pred_path),
        "source_predictions_sha256": file_sha256(pred_path),
        "num_shapes": len(shape_ids),
        "icp_iters": 20,
        "icp_keep": 0.95,
        "max_angle_deg": 6.0,
        "wall_s": round(wall_s, 3),
        "median_shape_s": round(float(np.median([r[4] for r in results])), 4) if results else 0.0,
    }
    raw_path = save_raw_candidates(
        out_dir / "raw_candidates.npz",
        [r[0] for r in results],
        [r[1] for r in results],
        [r[2] for r in results],
        [r[3] for r in results],
        [r[4] for r in results],
        meta,
    )
    npz_path = save_predictions_npz(
        out_dir / "predictions.npz",
        [r[0] for r in results],
        [r[1] for r in results],
        postprocess_params={"mode": "reflective_icp", "iters": 20, "keep": 0.95, "max_angle_deg": 6.0},
    )
    (out_dir / "refine_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Refined {len(results)} shapes -> {npz_path} & {raw_path} in {wall_s:.1f}s")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    ds = args.dataset.expanduser().resolve()
    require_valid_split(ds)
    core = _load_metrics_core()

    geom_path = args.geom_candidates.expanduser().resolve()
    shape_ids, geom_by_id, geom_meta = load_raw_candidates(geom_path)
    net_by_id = None
    net_meta = None
    if args.net_candidates is not None:
        net_path = args.net_candidates.expanduser().resolve()
        _, net_by_id, net_meta = load_raw_candidates(net_path)
        missing = [sid for sid in shape_ids if sid not in net_by_id]
        if missing:
            raise ValueError(f"net_candidates missing {len(missing)} shape_ids from geom_candidates")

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

    deltas = (0.0,) if net_by_id is None else DEFAULT_HYBRID_DELTAS
    thresholds = DEFAULT_GEOM_THRESHOLDS if net_by_id is None else DEFAULT_HYBRID_THRESHOLDS

    sweep: list[dict[str, Any]] = []
    for delta in deltas:
        for thr in thresholds:
            aps = []
            exacts = []
            tp_sum = fp_sum = fn_sum = 0
            for sid, cat, pts, gt in shapes:
                g_pl, g_res = geom_by_id[sid]
                n_pl, n_res = net_by_id[sid] if net_by_id is not None else (None, None)
                pred = combine_candidates(g_pl, g_res, n_pl, n_res, delta=delta, threshold=thr)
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
                    "delta": float(delta),
                    "threshold": float(thr),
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
        "mode": "hybrid" if net_by_id is not None else "geometric",
        "calibration_dataset": str(ds),
        "calibration_split": "valid",
        "angle_threshold_deg": args.angle_threshold,
        "epsilon_rate": args.epsilon_rate,
        "exclude_categories": list(args.exclude_categories),
        "geom_candidates_path": str(geom_path),
        "geom_candidates_sha256": file_sha256(geom_path),
        "geom_meta": geom_meta,
        "net_candidates_path": str(args.net_candidates.resolve()) if args.net_candidates else None,
        "net_candidates_sha256": file_sha256(args.net_candidates.resolve()) if args.net_candidates else None,
        "net_meta": net_meta,
        "operating_points": {
            "best_map": {"delta": best_map["delta"], "threshold": best_map["threshold"], "valid_metrics": best_map},
            "best_f1": {"delta": best_f1["delta"], "threshold": best_f1["threshold"], "valid_metrics": best_f1},
        },
        "sweep": sweep,
    }
    out_json = args.output_json.expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Frozen on valid ({len(shapes)} filtered shapes): best_map={best_map['delta']}/{best_map['threshold']} (mAP={best_map['filtered_mAP_standard']}, F1={best_map['filtered_micro_f1']}) | best_f1={best_f1['delta']}/{best_f1['threshold']} (mAP={best_f1['filtered_mAP_standard']}, F1={best_f1['filtered_micro_f1']})")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    frozen_path = args.frozen_json.expanduser().resolve()
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen.get("calibration_split") != "valid":
        raise ValueError(f"Refusing frozen config not calibrated on valid split: {frozen_path}")
    op = frozen["operating_points"][args.operating_point]
    delta = float(op["delta"])
    thr = float(op["threshold"])

    geom_path = args.geom_candidates.expanduser().resolve()
    shape_ids, geom_by_id, _ = load_raw_candidates(geom_path)
    net_by_id = None
    if frozen.get("mode") == "hybrid":
        if args.net_candidates is None:
            raise ValueError("--net-candidates is required when applying a hybrid frozen config.")
        _, net_by_id, _ = load_raw_candidates(args.net_candidates.expanduser().resolve())
        missing = [sid for sid in shape_ids if sid not in net_by_id]
        if missing:
            raise ValueError(f"net_candidates missing {len(missing)} shape_ids from geom_candidates")

    planes_list = []
    for sid in shape_ids:
        g_pl, g_res = geom_by_id[sid]
        n_pl, n_res = net_by_id[sid] if net_by_id is not None else (None, None)
        planes_list.append(combine_candidates(g_pl, g_res, n_pl, n_res, delta=delta, threshold=thr))

    out_path = args.output.expanduser().resolve()
    save_predictions_npz(
        out_path,
        shape_ids,
        planes_list,
        postprocess_params={
            "mode": f"{frozen['mode']}_{args.operating_point}",
            "delta": delta,
            "threshold": thr,
            "frozen_json_sha256": file_sha256(frozen_path),
            "calibration_split": "valid",
        },
    )
    print(f"Wrote {out_path} ({len(shape_ids)} shapes, delta={delta}, threshold={thr})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("propose", help="Run Fibonacci + reflective ICP proposals on a split.")
    p1.add_argument("--dataset", type=Path, required=True)
    p1.add_argument("--output-dir", type=Path, required=True)
    p1.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p1.add_argument("--max-shapes", type=int, default=None)
    p1.add_argument("--subset-seed", type=int, default=0)
    p1.set_defaults(func=cmd_propose)

    p2 = sub.add_parser("refine-net", help="Refine network predictions.npz with reflective ICP.")
    p2.add_argument("--dataset", type=Path, required=True)
    p2.add_argument("--predictions", type=Path, required=True)
    p2.add_argument("--output-dir", type=Path, required=True)
    p2.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p2.add_argument("--max-shapes", type=int, default=None)
    p2.add_argument("--subset-seed", type=int, default=0)
    p2.set_defaults(func=cmd_refine_net)

    p3 = sub.add_parser("calibrate", help="Freeze operating points strictly on valid.h5.")
    p3.add_argument("--dataset", type=Path, required=True)
    p3.add_argument("--geom-candidates", type=Path, required=True)
    p3.add_argument("--net-candidates", type=Path, default=None)
    p3.add_argument("--output-json", type=Path, required=True)
    p3.add_argument("--angle-threshold", type=float, default=1.0)
    p3.add_argument("--epsilon-rate", type=float, default=0.01)
    p3.add_argument("--exclude-categories", nargs="*", default=["cylinder", "revolution"])
    p3.set_defaults(func=cmd_calibrate)

    p4 = sub.add_parser("apply", help="Apply frozen valid.h5 parameters to emit predictions.npz.")
    p4.add_argument("--frozen-json", type=Path, required=True)
    p4.add_argument("--operating-point", choices=("best_map", "best_f1"), required=True)
    p4.add_argument("--geom-candidates", type=Path, required=True)
    p4.add_argument("--net-candidates", type=Path, default=None)
    p4.add_argument("--output", type=Path, required=True)
    p4.set_defaults(func=cmd_apply)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
