"""Dataset readers, model adapters, and external prediction I/O for the unified evaluator.

Supports:
  1. DenseSymmetryNet (LightningSymmetryModel: PCT, PCT_MHA, PCT_TNet, PCT_MultiScale, PointNetDense)
  2. PointNetGlobal (LightningSantelicesPointNet)
  3. External predictions (.npz or .jsonl) evaluated against the exact same HDF5 ground truth.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
from tqdm import tqdm

from src.metrics.core import ShapeEvalRecord, evaluate_shape, parse_shape_metadata
from src.utils.traceability import detect_gpu_name
from src.metrics.postprocess import (
    PostprocessConfig,
    init_cpu_worker,
    process_dense_chunk_task,
    process_dense_shape_task,
)


@dataclass
class AdapterRunResult:
    """Outputs and runtime telemetry collected by any evaluation adapter."""

    records: list[ShapeEvalRecord]
    model_type: str
    hparams: dict[str, Any] = field(default_factory=dict)
    num_params_total: int | None = None
    num_params_trainable: int | None = None
    peak_vram_gb: float | None = None
    device: str = "cpu"
    gpu_name: str | None = None
    io_h5_s: float = 0.0
    gpu_forward_s: float = 0.0
    gpu_filter_transfer_s: float = 0.0
    postprocess_cpu_sum_s: float = 0.0
    metrics_cpu_sum_s: float = 0.0
    total_wall_s: float = 0.0
    avg_candidates_above_thresh: float | None = None
    avg_clusters_per_shape: float | None = None
    missing_external_ids: int = 0
    extra_external_ids: int = 0
    saved_shape_ids: list[str] = field(default_factory=list)
    saved_planes: list[np.ndarray] = field(default_factory=list)


def compute_file_sha256(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
    return torch.device(requested)


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def inspect_checkpoint_metadata(checkpoint_path: str | Path) -> tuple[str, str]:
    """Inspect a Lightning checkpoint to infer ``(model_type, head_type)``.

    Returns:
        - ``("dense", head_type)`` for ``LightningSymmetryModel`` checkpoints, where
          ``head_type`` is ``"dense"`` (default for thesis checkpoints), ``"global"``,
          or ``"query_attn"``.
        - ``("pointnet_global", "global")`` for ``LightningSantelicesPointNet``.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hparams = ckpt.get("hyper_parameters", {}) or {}
    state_dict = ckpt.get("state_dict", {}) or {}

    if "encoder_type" in hparams or any(
        k.startswith(("net.normal_head.", "net.head.")) for k in state_dict
    ):
        head_type = str(hparams.get("head_type", "dense"))
        return "dense", head_type

    if "reflection_symmetry_distance_weight" in hparams or any(
        k.startswith("net.plane_heads.") for k in state_dict
    ):
        return "pointnet_global", "global"

    raise ValueError(
        f"Could not auto-detect model_type for checkpoint {checkpoint_path}. "
        "Pass --model-type dense or --model-type pointnet_global explicitly."
    )


def detect_checkpoint_model_type(checkpoint_path: str | Path) -> str:
    """Inspect a Lightning checkpoint to infer 'dense' vs 'pointnet_global'."""
    model_type, _ = inspect_checkpoint_metadata(checkpoint_path)
    return model_type


def iter_h5_batches(
    h5_file: h5py.File,
    shape_ids: list[str],
    batch_size: int,
) -> Iterator[
    tuple[
        list[str],
        list[str],
        list[str],
        list[np.ndarray],
        list[np.ndarray],
        float,
    ]
]:
    """Stream batches of shapes from an open HDF5 file without retaining the full dataset."""
    for start in range(0, len(shape_ids), batch_size):
        t0 = time.perf_counter()
        batch_ids = shape_ids[start : start + batch_size]
        cats: list[str] = []
        perts: list[str] = []
        pts_list: list[np.ndarray] = []
        gt_list: list[np.ndarray] = []

        for sid in batch_ids:
            group = h5_file[sid]
            pts = np.asarray(group["points"][:], dtype=np.float32)
            if "planar_symmetries" in group:
                gt = np.asarray(group["planar_symmetries"][:], dtype=np.float32).reshape(
                    -1, 6
                )
            else:
                gt = np.empty((0, 6), dtype=np.float32)

            cat, pert = parse_shape_metadata(sid)
            cats.append(cat)
            perts.append(pert)
            pts_list.append(pts)
            gt_list.append(gt)

        io_s = time.perf_counter() - t0
        yield batch_ids, cats, perts, pts_list, gt_list, io_s


def _stack_point_batches(
    pts_list: list[np.ndarray],
) -> list[tuple[list[int], np.ndarray]]:
    """Group points by shape (usually 1 single group of uniform N=1024) for batched forward."""
    if not pts_list:
        return []
    first_shape = pts_list[0].shape
    if all(p.shape == first_shape for p in pts_list):
        return [(list(range(len(pts_list))), np.stack(pts_list, axis=0))]

    # Fallback if a custom external HDF5 mixes different point counts N
    groups: dict[tuple[int, ...], list[int]] = {}
    for idx, pts in enumerate(pts_list):
        groups.setdefault(pts.shape, []).append(idx)
    return [
        (indices, np.stack([pts_list[i] for i in indices], axis=0))
        for indices in groups.values()
    ]


def save_predictions_npz(
    output_path: str | Path,
    shape_ids: list[str],
    planes_list: list[np.ndarray],
    postprocess_params: dict[str, Any] | None = None,
) -> Path:
    """Save consolidated predictions in the standard CSR-style .npz schema.

    ``postprocess_params`` (optional) is stored as a JSON string under ``postprocess_json`` so a
    later ``--model-type external`` re-scoring can recover the post-processing of origin. The
    extra key is ignored by ``load_external_predictions`` (older readers keep working).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    offsets = np.zeros(len(shape_ids) + 1, dtype=np.int64)
    chunks: list[np.ndarray] = []
    cursor = 0
    for i, planes in enumerate(planes_list):
        arr = np.asarray(planes, dtype=np.float32)
        if arr.size == 0:
            arr = np.empty((0, 7), dtype=np.float32)
        else:
            arr = arr.reshape(-1, 7)
        chunks.append(arr)
        cursor += arr.shape[0]
        offsets[i + 1] = cursor

    stacked = (
        np.concatenate(chunks, axis=0)
        if cursor > 0
        else np.empty((0, 7), dtype=np.float32)
    )
    extra: dict[str, Any] = {}
    if postprocess_params is not None:
        extra["postprocess_json"] = np.asarray(
            json.dumps(_to_json_safe(postprocess_params), sort_keys=True)
        )
    np.savez_compressed(
        out,
        shape_ids=np.asarray(shape_ids, dtype=str),
        planes=stacked,
        offsets=offsets,
        **extra,
    )
    return out


def load_source_postprocess(predictions_path: str | Path) -> dict[str, Any] | None:
    """Recover the post-processing that produced an external predictions file, if recorded.

    Lookup order: (1) ``postprocess_json`` inside the ``.npz``; (2) the sibling ``summary.json``
    written by ``src.metrics.evaluate`` next to the predictions (``postprocess_params``; if that
    summary is itself an ``external`` re-scoring, its own recorded ``source`` is used).
    Returns the parameter dict plus ``origin`` (where it was found), or ``None``.
    """
    path = Path(predictions_path)
    if path.suffix.casefold() == ".npz" and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if "postprocess_json" in data.files:
                    params = json.loads(str(data["postprocess_json"]))
                    if isinstance(params, dict) and params:
                        return {**params, "origin": "npz"}
        except Exception:
            pass
    sibling = path.parent / "summary.json"
    if sibling.is_file():
        try:
            payload = json.loads(sibling.read_text(encoding="utf-8"))
            pp = payload.get("postprocess_params") or {}
            if payload.get("model_type") == "external":
                pp = pp.get("source") or {}
            if isinstance(pp, dict) and pp.get("mode") not in (None, "external"):
                return {**pp, "origin": "summary.json"}
        except Exception:
            pass
    return None


def load_external_predictions(path: str | Path) -> dict[str, np.ndarray]:
    """Load external predictions from standard .npz or .jsonl into {shape_id: (P, 7)}."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"External predictions file not found: {file_path}")

    suffix = file_path.suffix.casefold()
    preds_by_id: dict[str, np.ndarray] = {}

    if suffix == ".npz":
        with np.load(file_path, allow_pickle=False) as data:
            required = {"shape_ids", "planes", "offsets"}
            missing = required - set(data.files)
            if missing:
                raise ValueError(
                    f"Invalid .npz predictions schema in {file_path}; missing keys: {sorted(missing)}"
                )
            shape_ids = [str(s) for s in data["shape_ids"].tolist()]
            planes = np.asarray(data["planes"], dtype=np.float32)
            offsets = np.asarray(data["offsets"], dtype=np.int64)

            if offsets.ndim != 1 or len(offsets) != len(shape_ids) + 1:
                raise ValueError(
                    f"Expected offsets length {len(shape_ids) + 1}, got {offsets.shape}"
                )
            if planes.size == 0:
                planes = np.empty((0, 7), dtype=np.float32)
            elif planes.ndim != 2 or planes.shape[1] not in (6, 7):
                raise ValueError(
                    f"Expected planes with shape (total_P, 6 or 7), got {planes.shape}"
                )

            if planes.shape[1] == 6:
                ones = np.ones((planes.shape[0], 1), dtype=np.float32)
                planes = np.concatenate([planes, ones], axis=1)

            if (
                int(offsets[0]) != 0
                or int(offsets[-1]) != int(planes.shape[0])
                or bool(np.any(np.diff(offsets) < 0))
            ):
                raise ValueError(
                    f"Malformed offsets in {file_path}: expected monotonic offsets "
                    f"from 0 to {planes.shape[0]}, got start={int(offsets[0])}, end={int(offsets[-1])}."
                )

            for idx, sid in enumerate(shape_ids):
                if sid in preds_by_id:
                    raise ValueError(
                        f"Duplicate shape_id {sid!r} found in external predictions {file_path}."
                    )
                start, end = int(offsets[idx]), int(offsets[idx + 1])
                preds_by_id[sid] = planes[start:end].copy()
        return preds_by_id

    if suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "shape_id" not in row or "planes" not in row:
                    raise ValueError(
                        f"Line {line_no} in {file_path} must contain 'shape_id' and 'planes'."
                    )
                sid = str(row["shape_id"])
                if sid in preds_by_id:
                    raise ValueError(
                        f"Duplicate shape_id {sid!r} at line {line_no} in {file_path}."
                    )
                raw_planes = row["planes"]
                if not raw_planes:
                    preds_by_id[sid] = np.empty((0, 7), dtype=np.float32)
                    continue
                arr = np.asarray(raw_planes, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if arr.shape[1] == 6:
                    ones = np.ones((arr.shape[0], 1), dtype=np.float32)
                    arr = np.concatenate([arr, ones], axis=1)
                elif arr.shape[1] != 7:
                    raise ValueError(
                        f"Line {line_no} in {file_path} has invalid plane shape {arr.shape}."
                    )
                preds_by_id[sid] = arr
        return preds_by_id

    raise ValueError(
        f"Unsupported external predictions format {suffix!r}; expected '.npz' or '.jsonl'."
    )


@dataclass
class _VariantAccumulator:
    """Per-post-processing-variant outputs collected during a shared GPU forward."""

    records: list[ShapeEvalRecord] = field(default_factory=list)
    saved_ids: list[str] = field(default_factory=list)
    saved_planes: list[np.ndarray] = field(default_factory=list)
    post_cpu_sum_s: float = 0.0
    eval_cpu_sum_s: float = 0.0
    total_clusters: int = 0


def evaluate_dense_checkpoint(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    post_config: PostprocessConfig,
    eval_kwargs: dict[str, Any],
    device_str: str = "auto",
    batch_size: int = 64,
    workers: int = 0,
    amp_mode: str = "none",
    allow_tf32: bool = False,
    max_shapes: int | None = None,
    save_predictions: bool = False,
    show_progress: bool = True,
) -> AdapterRunResult:
    """Run batched GPU inference + (optionally overlapped parallel CPU) postprocess & eval."""
    return evaluate_dense_checkpoint_multi(
        checkpoint_path,
        dataset_path,
        post_configs=[post_config],
        eval_kwargs=eval_kwargs,
        device_str=device_str,
        batch_size=batch_size,
        workers=workers,
        amp_mode=amp_mode,
        allow_tf32=allow_tf32,
        max_shapes=max_shapes,
        save_predictions=save_predictions,
        show_progress=show_progress,
    )[0]


def evaluate_dense_checkpoint_multi(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    post_configs: Sequence[PostprocessConfig],
    eval_kwargs: dict[str, Any],
    device_str: str = "auto",
    batch_size: int = 64,
    workers: int = 0,
    amp_mode: str = "none",
    allow_tf32: bool = False,
    max_shapes: int | None = None,
    save_predictions: bool = False,
    show_progress: bool = True,
) -> list[AdapterRunResult]:
    """ONE GPU forward per batch, every post-processing variant applied on the same outputs.

    The confidence-filtered candidates of each batch (compact: only ``conf > threshold``) are
    consolidated and scored once per entry of ``post_configs`` and then discarded, so memory
    stays flat regardless of the number of variants. All variants must share the same
    ``conf_threshold`` (it defines which candidates leave the GPU). Returns one
    ``AdapterRunResult`` per variant, in the order of ``post_configs``; the GPU cost fields
    (forward, filter/transfer, VRAM, wall) describe the single shared forward.
    """
    from src.model.LightningSymmetryModel import LightningSymmetryModel

    if not post_configs:
        raise ValueError("post_configs must contain at least one PostprocessConfig.")
    conf_thresholds = {float(c.conf_threshold) for c in post_configs}
    if len(conf_thresholds) != 1:
        raise ValueError(
            "All post-processing variants must share conf_threshold "
            f"(got {sorted(conf_thresholds)}); it decides which candidates leave the GPU."
        )
    conf_thresh = conf_thresholds.pop()
    n_var = len(post_configs)

    device = resolve_device(device_str)
    gpu_name = None
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device) or detect_gpu_name(device.index or 0)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    model = LightningSymmetryModel.load_from_checkpoint(
        str(checkpoint_path), map_location="cpu"
    )
    model.eval()
    model = model.to(device)

    num_params_total = sum(p.numel() for p in model.parameters())
    num_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hparams = _to_json_safe(dict(model.hparams))

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp_mode)
    if amp_mode not in ("none", "fp16", "bf16"):
        raise ValueError(f"Unsupported amp_mode={amp_mode!r}; use 'none', 'fp16', or 'bf16'.")

    post_kwargs_list = [c.to_dict() for c in post_configs]
    need_slots = any(c.mode == "slot_agg_nms" for c in post_configs)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    accs = [_VariantAccumulator() for _ in range(n_var)]

    io_h5_s = 0.0
    gpu_forward_s = 0.0
    gpu_filter_transfer_s = 0.0
    total_candidates = 0
    n_shapes_done = 0

    wall_t0 = time.perf_counter()

    with h5py.File(str(dataset_path), "r") as h5_file:
        shape_ids = list(h5_file.keys())
        if max_shapes is not None:
            shape_ids = shape_ids[:max_shapes]

        effective_workers = workers if (workers > 0 and len(shape_ids) >= 16) else 0
        executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(
                max_workers=effective_workers, initializer=init_cpu_worker
            )
            if effective_workers > 0
            else None
        )
        in_flight: deque[tuple[int, Future]] = deque()
        max_in_flight = max(2, effective_workers * 3) if effective_workers > 0 else 0

        def _consume_chunk_results(
            vi: int,
            chunk_results: list[tuple[ShapeEvalRecord, np.ndarray | None, float, float, int]],
        ) -> None:
            acc = accs[vi]
            for rec, planes_out, p_s, e_s, n_cl in chunk_results:
                acc.records.append(rec)
                acc.post_cpu_sum_s += p_s
                acc.eval_cpu_sum_s += e_s
                acc.total_clusters += n_cl
                if save_predictions:
                    acc.saved_ids.append(rec.shape_id)
                    acc.saved_planes.append(
                        planes_out
                        if planes_out is not None
                        else np.empty((0, 7), dtype=np.float32)
                    )

        try:
            num_batches = math.ceil(len(shape_ids) / batch_size) if shape_ids else 0
            iterator = iter_h5_batches(h5_file, shape_ids, batch_size)
            if show_progress:
                iterator = tqdm(
                    iterator, total=num_batches, desc="Evaluating DenseSymmetryNet"
                )

            with torch.inference_mode():
                for batch_ids, cats, perts, pts_list, gt_list, b_io_s in iterator:
                    io_h5_s += b_io_s
                    b_size = len(batch_ids)
                    n_shapes_done += b_size
                    # Compact per-shape raw candidates (conf > threshold): (norm, conf, cent, slots)
                    batch_cands: list[Any] = [None] * b_size

                    for indices, pts_np_batch in _stack_point_batches(pts_list):
                        pts_t = (
                            torch.from_numpy(pts_np_batch)
                            .permute(0, 2, 1)
                            .contiguous()
                        )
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
                        t_fwd = time.perf_counter()
                        with amp_ctx:
                            pred_n, pred_c, pred_cent = model(pts_t)
                        _cuda_sync(device)
                        gpu_forward_s += time.perf_counter() - t_fwd

                        # Filter high-confidence candidates on GPU before host transfer
                        t_flt = time.perf_counter()
                        m_slots = int(pred_n.shape[2])
                        for local_b, orig_b in enumerate(indices):
                            c_flat = pred_c[local_b].reshape(-1)
                            valid_idx = torch.nonzero(
                                c_flat > conf_thresh, as_tuple=False
                            ).squeeze(1)
                            n_valid = int(valid_idx.numel())
                            total_candidates += n_valid

                            if n_valid == 0:
                                v_norm = np.empty((0, 3), dtype=np.float32)
                                v_conf = np.empty((0,), dtype=np.float32)
                                v_cent = np.empty((0, 3), dtype=np.float32)
                                v_slots = (
                                    np.empty((0,), dtype=np.int32)
                                    if need_slots
                                    else None
                                )
                            else:
                                n_flat = pred_n[local_b].reshape(-1, 3)
                                point_idx = torch.div(
                                    valid_idx, m_slots, rounding_mode="floor"
                                )
                                v_norm = (
                                    n_flat[valid_idx]
                                    .to(torch.float32)
                                    .cpu()
                                    .numpy()
                                )
                                v_conf = (
                                    c_flat[valid_idx]
                                    .to(torch.float32)
                                    .cpu()
                                    .numpy()
                                )
                                v_cent = (
                                    pred_cent[local_b, point_idx]
                                    .to(torch.float32)
                                    .cpu()
                                    .numpy()
                                )
                                v_slots = (
                                    torch.remainder(valid_idx, m_slots)
                                    .to(torch.int32)
                                    .cpu()
                                    .numpy()
                                    if need_slots
                                    else None
                                )
                            batch_cands[orig_b] = (v_norm, v_conf, v_cent, v_slots)
                        gpu_filter_transfer_s += time.perf_counter() - t_flt

                    # Every variant consumes the SAME candidates (no second forward).
                    for vi in range(n_var):
                        batch_payloads = [
                            (
                                batch_ids[i],
                                cats[i],
                                perts[i],
                                pts_list[i],
                                gt_list[i],
                                batch_cands[i][0],
                                batch_cands[i][1],
                                batch_cands[i][2],
                                post_kwargs_list[vi],
                                eval_kwargs,
                                save_predictions,
                                batch_cands[i][3],
                            )
                            for i in range(b_size)
                        ]
                        if executor is None:
                            for payload in batch_payloads:
                                _consume_chunk_results(
                                    vi, [process_dense_shape_task(payload)]
                                )
                        else:
                            # Split batch across workers so heavy shapes don't bottleneck one worker
                            chunk_size = max(
                                1,
                                min(8, math.ceil(len(batch_payloads) / effective_workers)),
                            )
                            for c_start in range(0, len(batch_payloads), chunk_size):
                                chunk = batch_payloads[c_start : c_start + chunk_size]
                                in_flight.append(
                                    (vi, executor.submit(process_dense_chunk_task, chunk))
                                )
                                while len(in_flight) >= max_in_flight:
                                    done_vi, fut = in_flight.popleft()
                                    _consume_chunk_results(done_vi, fut.result())
                    del batch_cands

            while in_flight:
                done_vi, fut = in_flight.popleft()
                _consume_chunk_results(done_vi, fut.result())
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    total_wall_s = time.perf_counter() - wall_t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else None
    )

    return [
        AdapterRunResult(
            records=acc.records,
            model_type="dense",
            hparams=hparams,
            num_params_total=num_params_total,
            num_params_trainable=num_params_trainable,
            peak_vram_gb=peak_vram_gb,
            device=str(device),
            gpu_name=gpu_name,
            io_h5_s=io_h5_s,
            gpu_forward_s=gpu_forward_s,
            gpu_filter_transfer_s=gpu_filter_transfer_s,
            postprocess_cpu_sum_s=acc.post_cpu_sum_s,
            metrics_cpu_sum_s=acc.eval_cpu_sum_s,
            total_wall_s=total_wall_s,
            avg_candidates_above_thresh=(
                (total_candidates / n_shapes_done) if n_shapes_done else 0.0
            ),
            avg_clusters_per_shape=(
                (acc.total_clusters / len(acc.records)) if acc.records else 0.0
            ),
            saved_shape_ids=acc.saved_ids,
            saved_planes=acc.saved_planes,
        )
        for acc in accs
    ]


def evaluate_pointnet_global_checkpoint(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    eval_kwargs: dict[str, Any],
    device_str: str = "auto",
    batch_size: int = 64,
    amp_mode: str = "none",
    allow_tf32: bool = False,
    max_shapes: int | None = None,
    save_predictions: bool = False,
    show_progress: bool = True,
) -> AdapterRunResult:
    """Evaluate LightningSantelicesPointNet in GPU batches without DBSCAN."""
    from src.model.LightningSantelicesPointNet import LightningSantelicesPointNet

    device = resolve_device(device_str)
    gpu_name = None
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device) or detect_gpu_name(device.index or 0)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    model = LightningSantelicesPointNet.load_from_checkpoint(
        str(checkpoint_path), map_location="cpu"
    )
    model.eval()
    model = model.to(device)

    num_params_total = sum(p.numel() for p in model.parameters())
    num_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hparams = _to_json_safe(dict(model.hparams))

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp_mode)
    if amp_mode not in ("none", "fp16", "bf16"):
        raise ValueError(f"Unsupported amp_mode={amp_mode!r}; use 'none', 'fp16', or 'bf16'.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    records: list[ShapeEvalRecord] = []
    saved_ids: list[str] = []
    saved_planes: list[np.ndarray] = []

    io_h5_s = 0.0
    gpu_forward_s = 0.0
    eval_cpu_sum_s = 0.0
    wall_t0 = time.perf_counter()

    with h5py.File(str(dataset_path), "r") as h5_file:
        shape_ids = list(h5_file.keys())
        if max_shapes is not None:
            shape_ids = shape_ids[:max_shapes]

        num_batches = math.ceil(len(shape_ids) / batch_size) if shape_ids else 0
        iterator = iter_h5_batches(h5_file, shape_ids, batch_size)
        if show_progress:
            iterator = tqdm(
                iterator, total=num_batches, desc="Evaluating PointNetGlobal"
            )

        with torch.inference_mode():
            for batch_ids, cats, perts, pts_list, gt_list, b_io_s in iterator:
                io_h5_s += b_io_s
                b_preds: list[np.ndarray | None] = [None] * len(batch_ids)

                for indices, pts_np_batch in _stack_point_batches(pts_list):
                    pts_t = (
                        torch.from_numpy(pts_np_batch)
                        .permute(0, 2, 1)
                        .contiguous()
                    )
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
                    t_fwd = time.perf_counter()
                    with amp_ctx:
                        planes_out = model(pts_t)  # (B, M, 7)
                    _cuda_sync(device)
                    gpu_forward_s += time.perf_counter() - t_fwd

                    planes_np = planes_out.to(torch.float32).cpu().numpy()
                    for local_b, orig_b in enumerate(indices):
                        b_preds[orig_b] = planes_np[local_b]

                t_ev = time.perf_counter()
                for i in range(len(batch_ids)):
                    pred_i = b_preds[i]
                    assert pred_i is not None
                    rec = evaluate_shape(
                        pts_list[i],
                        pred_i,
                        gt_list[i],
                        shape_id=batch_ids[i],
                        category=cats[i],
                        perturbation=perts[i],
                        **eval_kwargs,
                    )
                    records.append(rec)
                    if save_predictions:
                        saved_ids.append(batch_ids[i])
                        saved_planes.append(pred_i)
                eval_cpu_sum_s += time.perf_counter() - t_ev

    total_wall_s = time.perf_counter() - wall_t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else None
    )

    return AdapterRunResult(
        records=records,
        model_type="pointnet_global",
        hparams=hparams,
        num_params_total=num_params_total,
        num_params_trainable=num_params_trainable,
        peak_vram_gb=peak_vram_gb,
        device=str(device),
        gpu_name=gpu_name,
        io_h5_s=io_h5_s,
        gpu_forward_s=gpu_forward_s,
        postprocess_cpu_sum_s=0.0,
        metrics_cpu_sum_s=eval_cpu_sum_s,
        total_wall_s=total_wall_s,
        saved_shape_ids=saved_ids,
        saved_planes=saved_planes,
    )


def evaluate_external_predictions(
    predictions_path: str | Path,
    dataset_path: str | Path,
    *,
    eval_kwargs: dict[str, Any],
    max_shapes: int | None = None,
    strict_ids: bool = False,
    save_predictions: bool = False,
    show_progress: bool = True,
) -> AdapterRunResult:
    """Evaluate external predictions (.npz or .jsonl) against an HDF5 ground-truth split."""
    wall_t0 = time.perf_counter()
    preds_by_id = load_external_predictions(predictions_path)

    records: list[ShapeEvalRecord] = []
    saved_ids: list[str] = []
    saved_planes: list[np.ndarray] = []

    io_h5_s = 0.0
    eval_cpu_sum_s = 0.0
    missing_ids = 0

    with h5py.File(str(dataset_path), "r") as h5_file:
        shape_ids = list(h5_file.keys())
        if max_shapes is not None:
            shape_ids = shape_ids[:max_shapes]

        dataset_id_set = set(shape_ids)
        extra_ids = len(set(preds_by_id.keys()) - dataset_id_set)

        iterator = iter_h5_batches(h5_file, shape_ids, batch_size=256)
        if show_progress:
            iterator = tqdm(
                iterator,
                total=math.ceil(len(shape_ids) / 256) if shape_ids else 0,
                desc="Evaluating external predictions",
            )

        for batch_ids, cats, perts, pts_list, gt_list, b_io_s in iterator:
            io_h5_s += b_io_s
            t_ev = time.perf_counter()
            for i, sid in enumerate(batch_ids):
                if sid not in preds_by_id:
                    if strict_ids:
                        raise KeyError(
                            f"Shape ID {sid!r} from {dataset_path} missing in {predictions_path}."
                        )
                    missing_ids += 1
                    pred_i = np.empty((0, 7), dtype=np.float32)
                else:
                    pred_i = preds_by_id[sid]

                rec = evaluate_shape(
                    pts_list[i],
                    pred_i,
                    gt_list[i],
                    shape_id=sid,
                    category=cats[i],
                    perturbation=perts[i],
                    **eval_kwargs,
                )
                records.append(rec)
                if save_predictions:
                    saved_ids.append(sid)
                    saved_planes.append(pred_i)
            eval_cpu_sum_s += time.perf_counter() - t_ev

    total_wall_s = time.perf_counter() - wall_t0
    return AdapterRunResult(
        records=records,
        model_type="external",
        hparams={},
        device="cpu",
        io_h5_s=io_h5_s,
        metrics_cpu_sum_s=eval_cpu_sum_s,
        total_wall_s=total_wall_s,
        missing_external_ids=missing_ids,
        extra_external_ids=extra_ids,
        saved_shape_ids=saved_ids,
        saved_planes=saved_planes,
    )
