"""Unified CLI evaluator ("El Juez") for 3D reflection symmetry plane detection.

Examples:
    # DenseSymmetryNet (auto-detected from checkpoint)
    python -m src.metrics.evaluate \
        --checkpoint logs/relela/ablation-E20.../best.ckpt \
        --dataset data/Symmetria-Hard-100k-preproc/test.h5 \
        --output-dir resultados_evaluacion/paper/E20_hard100k \
        --append-csv resultados_evaluacion/paper/evaluations.csv

    # PointNetGlobal
    python -m src.metrics.evaluate \
        --checkpoint logs/pointnet-global.../last.ckpt \
        --dataset data/Symmetria-Hard-100k-preproc/test.h5 \
        --output-dir resultados_evaluacion/paper/PN_G_hard100k

    # External predictions (.npz or .jsonl)
    python -m src.metrics.evaluate \
        --model-type external \
        --predictions path/to/preds.npz \
        --dataset data/Symmetria-Hard-100k-preproc/test.h5 \
        --output-dir resultados_evaluacion/paper/external_hard100k
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.metrics.adapters import (
    AdapterRunResult,
    compute_file_sha256,
    detect_checkpoint_model_type,
    evaluate_dense_checkpoint,
    evaluate_external_predictions,
    evaluate_pointnet_global_checkpoint,
    inspect_checkpoint_metadata,
    save_predictions_npz,
)
from src.metrics.core import DEFAULT_EXCLUDED_CATEGORIES, aggregate_results
from src.metrics.postprocess import (
    PostprocessConfig,
    VALID_CLUSTER_REPS,
    VALID_DBSCAN_BACKENDS,
    VALID_POSTPROCESS_MODES,
)


EVALUATIONS_CSV_FIELDS = [
    "timestamp_utc",
    "run_name",
    "model_type",
    "encoder_type",
    "hidden_dim",
    "num_oa_layers",
    "num_heads",
    "mha_attention_mode",
    "w_rsd",
    "M_symmetries",
    "dataset_name",
    "dataset_path",
    "checkpoint_path",
    "checkpoint_sha256",
    "predictions_path",
    "git_commit",
    "git_dirty",
    "angle_threshold_deg",
    "epsilon_rate",
    "eval_conf_threshold",
    "matching_mode",
    "postprocess_mode",
    "post_conf_threshold",
    "dbscan_eps",
    "dbscan_min_samples",
    "cluster_rep",
    "all_count",
    "all_mAP_symmetria",
    "all_mAP_standard",
    "all_PHC",
    "all_micro_precision",
    "all_micro_recall",
    "all_micro_f1",
    "all_macro_precision",
    "all_macro_recall",
    "all_macro_f1",
    "all_exact_match_rate",
    "all_fp_per_shape",
    "all_mae_deg_micro",
    "all_mae_deg_macro",
    "all_mean_dist_err_micro",
    "all_mean_dist_err_rel_diag_micro",
    "filtered_count",
    "filtered_mAP_symmetria",
    "filtered_mAP_standard",
    "filtered_PHC",
    "filtered_micro_precision",
    "filtered_micro_recall",
    "filtered_micro_f1",
    "filtered_macro_precision",
    "filtered_macro_recall",
    "filtered_macro_f1",
    "filtered_exact_match_rate",
    "filtered_fp_per_shape",
    "filtered_mae_deg_micro",
    "filtered_mae_deg_macro",
    "filtered_mean_dist_err_micro",
    "filtered_mean_dist_err_rel_diag_micro",
    "num_params_total",
    "peak_vram_gb",
    "gpu_forward_ms_per_shape",
    "postprocess_cpu_ms_per_shape",
    "metrics_cpu_ms_per_shape",
    "wall_ms_per_shape",
    "total_wall_s",
    "batch_size",
    "workers",
    "device",
    "gpu_name",
    "summary_json_path",
]


def get_git_info(repo_dir: Path | None = None) -> tuple[str | None, bool | None]:
    """Return (short_commit_hash, is_dirty) for traceability, or (None, None)."""
    cwd = str(repo_dir or Path(__file__).resolve().parents[2])
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return commit, bool(status)
    except Exception:
        return None, None


def infer_dataset_name(dataset_path: Path) -> str:
    resolved = dataset_path.expanduser().resolve()
    parent = resolved.parent.name
    stem = resolved.stem
    if stem == "test":
        return parent or stem
    return f"{parent}_{stem}" if parent else stem


def infer_run_name(
    model_type: str,
    checkpoint: Path | None,
    predictions: Path | None,
    dataset_name: str,
) -> str:
    if checkpoint is not None:
        # Typical path: .../logs/<exp_name>/version_X/checkpoints/<ckpt>.ckpt
        parts = checkpoint.resolve().parts
        if "checkpoints" in parts:
            idx = parts.index("checkpoints")
            if idx >= 2:
                return f"{parts[idx - 2]}_{parts[idx - 1]}_{dataset_name}"
        return f"{checkpoint.stem}_{dataset_name}"
    if predictions is not None:
        return f"{predictions.stem}_{dataset_name}"
    return f"{model_type}_{dataset_name}"


def parse_workers(value: str) -> int:
    if value.strip().casefold() == "auto":
        return min(4, max(1, (os.cpu_count() or 2) // 2))
    parsed = int(value)
    if parsed < 0:
        raise ValueError("--workers must be >= 0 or 'auto'.")
    return parsed


def build_summary_payload(
    *,
    run_name: str,
    adapter_result: AdapterRunResult,
    metrics: dict[str, Any],
    dataset_path: Path,
    checkpoint_path: Path | None,
    checkpoint_sha256: str | None,
    predictions_path: Path | None,
    eval_params: dict[str, Any],
    postprocess_params: dict[str, Any],
    runtime_config: dict[str, Any],
    git_commit: str | None,
    git_dirty: bool | None,
    timestamp_utc: str,
) -> dict[str, Any]:
    n_shapes = len(adapter_result.records)
    denom = max(n_shapes, 1)

    cost_metrics = {
        "num_params_total": adapter_result.num_params_total,
        "num_params_trainable": adapter_result.num_params_trainable,
        "peak_vram_gb": (
            round(adapter_result.peak_vram_gb, 4)
            if adapter_result.peak_vram_gb is not None
            else None
        ),
        "gpu_forward_ms_per_shape": round(
            1000.0 * adapter_result.gpu_forward_s / denom, 4
        ),
        "gpu_filter_transfer_ms_per_shape": round(
            1000.0 * adapter_result.gpu_filter_transfer_s / denom, 4
        ),
        "postprocess_cpu_ms_per_shape": round(
            1000.0 * adapter_result.postprocess_cpu_sum_s / denom, 4
        ),
        "metrics_cpu_ms_per_shape": round(
            1000.0 * adapter_result.metrics_cpu_sum_s / denom, 4
        ),
        "io_h5_ms_per_shape": round(1000.0 * adapter_result.io_h5_s / denom, 4),
        "wall_ms_per_shape": round(1000.0 * adapter_result.total_wall_s / denom, 4),
        "total_wall_s": round(adapter_result.total_wall_s, 4),
        "avg_candidates_above_thresh": (
            round(adapter_result.avg_candidates_above_thresh, 2)
            if adapter_result.avg_candidates_above_thresh is not None
            else None
        ),
        "avg_clusters_per_shape": (
            round(adapter_result.avg_clusters_per_shape, 2)
            if adapter_result.avg_clusters_per_shape is not None
            else None
        ),
    }

    return {
        "schema_version": "2.0",
        "timestamp_utc": timestamp_utc,
        "run_name": run_name,
        "model_type": adapter_result.model_type,
        "traceability": {
            "dataset_name": infer_dataset_name(dataset_path),
            "dataset_path": str(dataset_path.resolve()),
            "num_shapes": n_shapes,
            "checkpoint_path": str(checkpoint_path.resolve()) if checkpoint_path else None,
            "checkpoint_sha256": checkpoint_sha256,
            "predictions_path": (
                str(predictions_path.resolve()) if predictions_path else None
            ),
            "missing_external_ids": adapter_result.missing_external_ids,
            "extra_external_ids": adapter_result.extra_external_ids,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
        "hparams": adapter_result.hparams,
        "eval_params": eval_params,
        "postprocess_params": postprocess_params,
        "runtime": {
            "device": adapter_result.device,
            "gpu_name": adapter_result.gpu_name,
            "cpu_count": os.cpu_count(),
            **runtime_config,
        },
        "cost": cost_metrics,
        "metrics": metrics,
    }


def build_csv_row(summary: dict[str, Any], summary_json_path: Path | None) -> dict[str, Any]:
    hp = summary.get("hparams") or {}
    tr = summary["traceability"]
    ev = summary["eval_params"]
    pp = summary["postprocess_params"]
    rt = summary["runtime"]
    cost = summary["cost"]
    m_all = summary["metrics"]["all"]
    m_flt = summary["metrics"]["filtered"]

    def _fmt(val: Any) -> Any:
        return "" if val is None else val

    return {
        "timestamp_utc": summary["timestamp_utc"],
        "run_name": summary["run_name"],
        "model_type": summary["model_type"],
        "encoder_type": _fmt(hp.get("encoder_type")),
        "hidden_dim": _fmt(hp.get("hidden_dim")),
        "num_oa_layers": _fmt(hp.get("num_oa_layers")),
        "num_heads": _fmt(hp.get("num_heads")),
        "mha_attention_mode": _fmt(hp.get("mha_attention_mode")),
        "w_rsd": _fmt(hp.get("w_rsd")),
        "M_symmetries": _fmt(hp.get("amount_of_plane_normals_predicted")),
        "dataset_name": tr["dataset_name"],
        "dataset_path": tr["dataset_path"],
        "checkpoint_path": _fmt(tr["checkpoint_path"]),
        "checkpoint_sha256": _fmt(tr["checkpoint_sha256"]),
        "predictions_path": _fmt(tr["predictions_path"]),
        "git_commit": _fmt(tr["git_commit"]),
        "git_dirty": _fmt(tr["git_dirty"]),
        "angle_threshold_deg": ev["angle_threshold_deg"],
        "epsilon_rate": ev["epsilon_rate"],
        "eval_conf_threshold": _fmt(ev["eval_conf_threshold"]),
        "matching_mode": ev["matching_mode"],
        "postprocess_mode": _fmt(pp.get("mode")),
        "post_conf_threshold": _fmt(pp.get("conf_threshold")),
        "dbscan_eps": _fmt(pp.get("dbscan_eps")),
        "dbscan_min_samples": _fmt(pp.get("dbscan_min_samples")),
        "cluster_rep": _fmt(pp.get("cluster_rep")),
        "all_count": m_all["count"],
        "all_mAP_symmetria": m_all["mAP_symmetria"],
        "all_mAP_standard": m_all["mAP_standard"],
        "all_PHC": m_all["PHC"],
        "all_micro_precision": m_all["micro_precision"],
        "all_micro_recall": m_all["micro_recall"],
        "all_micro_f1": m_all["micro_f1"],
        "all_macro_precision": m_all["macro_precision_per_shape"],
        "all_macro_recall": m_all["macro_recall_per_shape"],
        "all_macro_f1": m_all["macro_f1_per_shape"],
        "all_exact_match_rate": m_all["exact_match_rate"],
        "all_fp_per_shape": m_all["fp_per_shape"],
        "all_mae_deg_micro": _fmt(m_all["mae_deg_micro"]),
        "all_mae_deg_macro": _fmt(m_all["mae_deg_macro"]),
        "all_mean_dist_err_micro": _fmt(m_all["mean_dist_err_micro"]),
        "all_mean_dist_err_rel_diag_micro": _fmt(m_all["mean_dist_err_rel_diag_micro"]),
        "filtered_count": m_flt["count"],
        "filtered_mAP_symmetria": m_flt["mAP_symmetria"],
        "filtered_mAP_standard": m_flt["mAP_standard"],
        "filtered_PHC": m_flt["PHC"],
        "filtered_micro_precision": m_flt["micro_precision"],
        "filtered_micro_recall": m_flt["micro_recall"],
        "filtered_micro_f1": m_flt["micro_f1"],
        "filtered_macro_precision": m_flt["macro_precision_per_shape"],
        "filtered_macro_recall": m_flt["macro_recall_per_shape"],
        "filtered_macro_f1": m_flt["macro_f1_per_shape"],
        "filtered_exact_match_rate": m_flt["exact_match_rate"],
        "filtered_fp_per_shape": m_flt["fp_per_shape"],
        "filtered_mae_deg_micro": _fmt(m_flt["mae_deg_micro"]),
        "filtered_mae_deg_macro": _fmt(m_flt["mae_deg_macro"]),
        "filtered_mean_dist_err_micro": _fmt(m_flt["mean_dist_err_micro"]),
        "filtered_mean_dist_err_rel_diag_micro": _fmt(
            m_flt["mean_dist_err_rel_diag_micro"]
        ),
        "num_params_total": _fmt(cost["num_params_total"]),
        "peak_vram_gb": _fmt(cost["peak_vram_gb"]),
        "gpu_forward_ms_per_shape": cost["gpu_forward_ms_per_shape"],
        "postprocess_cpu_ms_per_shape": cost["postprocess_cpu_ms_per_shape"],
        "metrics_cpu_ms_per_shape": cost["metrics_cpu_ms_per_shape"],
        "wall_ms_per_shape": cost["wall_ms_per_shape"],
        "total_wall_s": cost["total_wall_s"],
        "batch_size": _fmt(rt.get("batch_size")),
        "workers": _fmt(rt.get("workers")),
        "device": rt["device"],
        "gpu_name": _fmt(rt.get("gpu_name")),
        "summary_json_path": str(summary_json_path.resolve()) if summary_json_path else "",
    }


def append_evaluation_csv(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    if file_exists:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            existing_header = next(csv.reader(fh), [])
        if existing_header != EVALUATIONS_CSV_FIELDS:
            raise ValueError(
                f"CSV schema mismatch in {csv_path}: existing header has "
                f"{len(existing_header)} columns, expected {len(EVALUATIONS_CSV_FIELDS)}."
            )
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EVALUATIONS_CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def write_per_shape_csv(output_path: Path, records: list[Any]) -> None:
    if not records:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_row = records[0].to_flat_dict()
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(first_row.keys()))
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_flat_dict())


def print_report(summary: dict[str, Any]) -> None:
    m_all = summary["metrics"]["all"]
    m_flt = summary["metrics"]["filtered"]
    cost = summary["cost"]

    def _f(val: float | None, fmt: str = ".4f") -> str:
        return "   n/a" if val is None else format(val, fmt)

    print("\n" + "=" * 102)
    print(f"RUN: {summary['run_name']}  |  MODEL: {summary['model_type']}  |  DATASET: {summary['traceability']['dataset_name']} (N={m_all['count']})")
    print("=" * 102)
    print(
        f"{'Split':<12} | {'mAP_Sym':>7} | {'mAP_Std':>7} | {'PHC':>7} | "
        f"{'uP':>6} | {'uR':>6} | {'uF1':>6} | {'mR':>6} | {'Exact':>6} | {'MAE_u':>6} | {'FP/sh':>5}"
    )
    print("-" * 102)
    for label, block in (("All", m_all), ("Filtered", m_flt)):
        print(
            f"{label:<12} | {_f(block['mAP_symmetria']):>7} | {_f(block['mAP_standard']):>7} | "
            f"{_f(block['PHC']):>7} | {_f(block['micro_precision']):>6} | {_f(block['micro_recall']):>6} | "
            f"{_f(block['micro_f1']):>6} | {_f(block['macro_recall_per_shape']):>6} | "
            f"{_f(block['exact_match_rate']):>6} | {_f(block['mae_deg_micro']):>6} | "
            f"{_f(block['fp_per_shape'], '.2f'):>5}"
        )
    print("-" * 102)
    print(
        f"Cost: wall={cost['total_wall_s']:.2f}s ({cost['wall_ms_per_shape']:.2f} ms/shape) | "
        f"GPU_fwd={cost['gpu_forward_ms_per_shape']:.2f} ms/sh | "
        f"Post_CPU={cost['postprocess_cpu_ms_per_shape']:.2f} ms/sh | "
        f"VRAM={cost['peak_vram_gb']} GB | Params={cost['num_params_total']}"
    )
    print("=" * 102)

    by_cat = summary["metrics"]["by_category"]
    if by_cat:
        print(
            f"{'Category':<18} | {'N':>5} | {'mAP_Sym':>7} | {'mAP_Std':>7} | {'PHC':>7} | "
            f"{'uP':>6} | {'uR':>6} | {'uF1':>6} | {'Exact':>6} | {'MAE_u':>6}"
        )
        print("-" * 102)
        for cat, b in by_cat.items():
            print(
                f"{cat:<18} | {b['count']:>5} | {_f(b['mAP_symmetria']):>7} | {_f(b['mAP_standard']):>7} | "
                f"{_f(b['PHC']):>7} | {_f(b['micro_precision']):>6} | {_f(b['micro_recall']):>6} | "
                f"{_f(b['micro_f1']):>6} | {_f(b['exact_match_rate']):>6} | {_f(b['mae_deg_micro']):>6}"
            )
        print("=" * 102 + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified symmetry plane evaluator (mAP_Symmetria, mAP_standard, PHC, micro/macro P/R/F1, MAE, cost)."
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Path to test HDF5 file.")
    parser.add_argument(
        "--model-type",
        default="auto",
        choices=("auto", "dense", "pointnet_global", "external"),
        help="Model adapter to use (default: auto).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to PyTorch Lightning .ckpt (for dense or pointnet_global).",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Path to external predictions (.npz or .jsonl) when --model-type external.",
    )
    parser.add_argument("--run-name", default=None, help="Optional identifier for this evaluation run.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where summary.json (and optional artifacts) will be saved.",
    )
    parser.add_argument(
        "--append-csv",
        type=Path,
        default=None,
        help="Optional path to append a flat summary row (e.g. evaluations.csv).",
    )

    # Core evaluation criteria
    parser.add_argument(
        "--angle-threshold",
        type=float,
        default=1.0,
        help="Max angular error in degrees for a TP match (default: 1.0).",
    )
    parser.add_argument(
        "--epsilon-rate",
        type=float,
        default=0.01,
        help="Max plane distance as fraction of bbox diagonal (default: 0.01 = 1%%).",
    )
    parser.add_argument(
        "--eval-conf-threshold",
        type=float,
        default=None,
        help=(
            "Confidence threshold applied during metric matching (strict >). "
            "Default: auto (0.9 for dense, 0.01 for pointnet_global, disabled for external)."
        ),
    )
    parser.add_argument(
        "--matching-mode",
        default="closest",
        choices=("closest", "first"),
        help="GT tie-breaking rule when multiple GTs fall within threshold (default: closest).",
    )
    parser.add_argument(
        "--exclude-categories",
        nargs="*",
        default=list(DEFAULT_EXCLUDED_CATEGORIES),
        help="Categories excluded from the 'filtered' summary (default: cylinder revolution).",
    )

    # Dense post-processing options
    parser.add_argument(
        "--postprocess",
        default="auto",
        choices=("auto", *VALID_POSTPROCESS_MODES),
        help=(
            "Post-processing mode for LightningSymmetryModel checkpoints "
            "(default: auto -> 'dbscan' for head_type='dense', 'none' for 'global'/'query_attn')."
        ),
    )
    parser.add_argument(
        "--post-conf-threshold",
        type=float,
        default=0.9,
        help="Pre-DBSCAN confidence threshold for dense models (default: 0.9).",
    )
    parser.add_argument(
        "--dbscan-eps",
        type=float,
        default=0.015,
        help="Cosine distance eps for DBSCAN or cosine NMS in slot_agg_nms (default: 0.015).",
    )
    parser.add_argument(
        "--dbscan-min-samples",
        type=int,
        default=10,
        help="DBSCAN min_samples or min votes per slot in slot_agg_nms (default: 10).",
    )
    parser.add_argument(
        "--cluster-rep",
        default="auto",
        choices=("auto", *VALID_CLUSTER_REPS),
        help=(
            "Representative selection per cluster/slot "
            "(default: auto -> 'max_conf' for dbscan, 'mean' for slot_agg_nms)."
        ),
    )
    parser.add_argument(
        "--dbscan-backend",
        default="veronese_ball_tree",
        choices=VALID_DBSCAN_BACKENDS,
        help=(
            "Exact cosine DBSCAN backend: 'veronese_ball_tree' (default, O(C log C)), "
            "'veronese_kd_tree', or 'precomputed' (legacy O(C^2) matrix)."
        ),
    )
    parser.add_argument(
        "--normalize-before-dbscan",
        action="store_true",
        help="Explicitly L2-normalize candidate normals before DBSCAN.",
    )

    # Runtime & I/O options
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--workers",
        default="auto",
        help="CPU workers for dense post-processing ('auto' or integer >= 0; 0=sequential).",
    )
    parser.add_argument("--amp", default="none", choices=("none", "fp16", "bf16"))
    parser.add_argument("--tf32", action="store_true", help="Enable TF32 matmul/cudnn on CUDA.")
    parser.add_argument("--max-shapes", type=int, default=None, help="Limit shapes for smoke tests.")
    parser.add_argument(
        "--strict-external",
        action="store_true",
        help="Fail if any HDF5 shape_id is missing from external predictions.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help=(
            "Save predictions as predictions.npz in --output-dir (post-processed planes "
            "for dense models; raw M candidate planes with confidences for pointnet_global)."
        ),
    )
    parser.add_argument(
        "--save-per-shape",
        action="store_true",
        help="Save per-shape metrics table as per_shape.csv in --output-dir.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA-256 hashing of the checkpoint file.",
    )
    parser.add_argument("--quiet", action="store_true", help="Disable progress bars and console tables.")
    return parser.parse_args(argv)


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = args.dataset.expanduser()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset HDF5 not found: {dataset_path}")

    model_type = args.model_type
    detected_head_type = "dense"
    if model_type == "auto":
        if args.predictions is not None:
            model_type = "external"
            detected_head_type = "external"
        elif args.checkpoint is not None:
            model_type, detected_head_type = inspect_checkpoint_metadata(args.checkpoint)
        else:
            raise ValueError("Provide either --checkpoint or --predictions.")
    elif model_type == "dense" and args.checkpoint is not None and args.postprocess == "auto":
        _, detected_head_type = inspect_checkpoint_metadata(args.checkpoint)

    if model_type == "external" and args.predictions is None:
        raise ValueError("--predictions is required when --model-type external.")
    if model_type in ("dense", "pointnet_global") and args.checkpoint is None:
        raise ValueError(f"--checkpoint is required when --model-type {model_type}.")

    # Resolve eval_conf_threshold defaults cleanly per model family
    eval_conf_threshold = args.eval_conf_threshold
    if eval_conf_threshold is None:
        if model_type == "dense":
            eval_conf_threshold = args.post_conf_threshold
        elif model_type == "pointnet_global":
            eval_conf_threshold = 0.01
        else:
            eval_conf_threshold = None

    eval_kwargs = {
        "angle_threshold_deg": args.angle_threshold,
        "epsilon_rate": args.epsilon_rate,
        "eval_conf_threshold": eval_conf_threshold,
        "matching_mode": args.matching_mode,
    }

    workers = parse_workers(str(args.workers))
    checkpoint_sha256: str | None = None
    if args.checkpoint is not None and not args.skip_sha256:
        checkpoint_sha256 = compute_file_sha256(args.checkpoint)

    if model_type == "dense":
        resolved_postprocess = args.postprocess
        if resolved_postprocess == "auto":
            resolved_postprocess = "dbscan" if detected_head_type == "dense" else "none"
        resolved_cluster_rep = args.cluster_rep
        if resolved_cluster_rep == "auto":
            resolved_cluster_rep = (
                "mean" if resolved_postprocess == "slot_agg_nms" else "max_conf"
            )
        post_config = PostprocessConfig(
            mode=resolved_postprocess,
            conf_threshold=args.post_conf_threshold,
            dbscan_eps=args.dbscan_eps,
            dbscan_min_samples=args.dbscan_min_samples,
            cluster_rep=resolved_cluster_rep,
            dbscan_backend=args.dbscan_backend,
            normalize_normals_before_dbscan=args.normalize_before_dbscan,
        )
        postprocess_params = post_config.to_dict()
        adapter_result = evaluate_dense_checkpoint(
            args.checkpoint,
            dataset_path,
            post_config=post_config,
            eval_kwargs=eval_kwargs,
            device_str=args.device,
            batch_size=args.batch_size,
            workers=workers,
            amp_mode=args.amp,
            allow_tf32=args.tf32,
            max_shapes=args.max_shapes,
            save_predictions=args.save_predictions,
            show_progress=not args.quiet,
        )
    elif model_type == "pointnet_global":
        postprocess_params = {"mode": "none"}
        adapter_result = evaluate_pointnet_global_checkpoint(
            args.checkpoint,
            dataset_path,
            eval_kwargs=eval_kwargs,
            device_str=args.device,
            batch_size=args.batch_size,
            amp_mode=args.amp,
            allow_tf32=args.tf32,
            max_shapes=args.max_shapes,
            save_predictions=args.save_predictions,
            show_progress=not args.quiet,
        )
    else:
        postprocess_params = {"mode": "external"}
        adapter_result = evaluate_external_predictions(
            args.predictions,
            dataset_path,
            eval_kwargs=eval_kwargs,
            max_shapes=args.max_shapes,
            strict_ids=args.strict_external,
            save_predictions=args.save_predictions,
            show_progress=not args.quiet,
        )

    metrics = aggregate_results(
        adapter_result.records,
        exclude_categories=args.exclude_categories,
    )

    dataset_name = infer_dataset_name(dataset_path)
    run_name = args.run_name or infer_run_name(
        model_type, args.checkpoint, args.predictions, dataset_name
    )
    git_commit, git_dirty = get_git_info()
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    summary = build_summary_payload(
        run_name=run_name,
        adapter_result=adapter_result,
        metrics=metrics,
        dataset_path=dataset_path,
        checkpoint_path=args.checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        predictions_path=args.predictions,
        eval_params={
            **eval_kwargs,
            "exclude_categories": list(args.exclude_categories),
        },
        postprocess_params=postprocess_params,
        runtime_config={
            "batch_size": args.batch_size if model_type != "external" else None,
            "workers": workers if model_type == "dense" else 0,
            "amp": args.amp if model_type != "external" else "none",
            "tf32": bool(args.tf32) if model_type != "external" else False,
            "max_shapes": args.max_shapes,
        },
        git_commit=git_commit,
        git_dirty=git_dirty,
        timestamp_utc=timestamp_utc,
    )

    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.save_predictions:
        save_predictions_npz(
            output_dir / "predictions.npz",
            adapter_result.saved_shape_ids,
            adapter_result.saved_planes,
        )

    if args.save_per_shape:
        write_per_shape_csv(output_dir / "per_shape.csv", adapter_result.records)

    if args.append_csv is not None:
        csv_row = build_csv_row(summary, summary_path)
        append_evaluation_csv(args.append_csv.expanduser(), csv_row)

    if not args.quiet:
        print_report(summary)
        print(f"Saved summary to: {summary_path.resolve()}")
        if args.append_csv is not None:
            print(f"Appended row to:  {args.append_csv.expanduser().resolve()}")

    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
