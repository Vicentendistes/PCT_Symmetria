"""Unified CLI evaluator ("El Juez") for 3D reflection symmetry plane detection.

Examples:
    # DenseSymmetryNet (auto-detected from checkpoint)
    python -m src.metrics.evaluate \
        --checkpoint logs/relela/ablation-E20.../best.ckpt \
        --dataset data/Symmetria-Hard-100k-preproc/test.h5 \
        --output-dir resultados_evaluacion/paper/E20_hard100k \
        --append-csv resultados_evaluacion/paper/evaluations.csv

    # Post-processing grid from ONE GPU forward (one subfolder + one CSV row per variant)
    python -m src.metrics.evaluate \
        --checkpoint logs/relela/ablation-E20.../best.ckpt \
        --dataset data/Symmetria-Hard-100k-preproc/test.h5 \
        --output-dir resultados_evaluacion/paper/E20_hard100k_grid \
        --postprocess-grid dbscan+mean,dbscan+max_conf,slot_agg_nms+mean,none \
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.metrics.adapters import (
    AdapterRunResult,
    compute_file_sha256,
    detect_checkpoint_model_type,
    evaluate_dense_checkpoint,
    evaluate_dense_checkpoint_multi,
    evaluate_external_predictions,
    evaluate_pointnet_global_checkpoint,
    inspect_checkpoint_metadata,
    load_source_postprocess,
    save_predictions_npz,
)
from src.metrics.core import DEFAULT_EXCLUDED_CATEGORIES, aggregate_results
from src.metrics.postprocess import (
    PostprocessConfig,
    VALID_CLUSTER_REPS,
    VALID_DBSCAN_BACKENDS,
    VALID_POSTPROCESS_MODES,
)
from src.metrics.provenance import (
    RUN_FIELDS,
    checkpoint_provenance,
    evaluation_key,
    infer_split,
    predictions_provenance,
    same_metrics,
)
from src.utils.traceability import (
    INIT_CHECKPOINT_FIELDS,
    detect_gpu_name,
    git_head_and_dirty,
    is_generic_dataset_name,
)

# Resolved ``--cluster-rep auto`` (aligned with the paper's official policy: DBSCAN + mean).
DEFAULT_CLUSTER_REP = "mean"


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
    # --- appended (schema v2.1): older CSVs are upgraded in place by append_evaluation_csv ---
    "postprocess_variant",
    "dedup_gt_planes",
    "gt_dedup_removed",
    "source_postprocess_mode",
    "source_post_conf_threshold",
    "source_dbscan_eps",
    "source_dbscan_min_samples",
    "source_cluster_rep",
    "source_postprocess_origin",
    *INIT_CHECKPOINT_FIELDS,
    *RUN_FIELDS,  # schema v2.2 (audit M-6)
]


def get_git_info(repo_dir: Path | None = None) -> tuple[str | None, bool | None]:
    """Return (commit_hash, is_dirty) for traceability, or (None, None).

    ``is_dirty`` only counts *tracked* modifications; untracked files (notebooks, screenshots,
    result folders) do not make the code dirty.
    """
    cwd = repo_dir or Path(__file__).resolve().parents[2]
    try:
        return git_head_and_dirty(cwd)
    except Exception:
        return None, None


def infer_dataset_name(dataset_path: Path) -> str:
    """Readable, collision-free dataset name.

    ``Symmetria-Hard-100k-preproc/test.h5`` -> ``Symmetria-Hard-100k-preproc`` (unchanged).
    When the folder is itself generic (``fold_0``, ``split1``...), the parent is prefixed:
    ``ShapeNet_Symmetry_850-folds/fold_0/test.h5`` -> ``ShapeNet_Symmetry_850-folds/fold_0``.
    """
    resolved = dataset_path.expanduser().resolve()
    parent = resolved.parent.name
    stem = resolved.stem
    base = parent if stem == "test" else (f"{parent}_{stem}" if parent else stem)
    if parent and is_generic_dataset_name(parent):
        grand = resolved.parent.parent.name
        if grand:
            return f"{grand}/{base}"
    return base or stem


def _refuse_foreign_output(output_dir: Path, dataset_path: Path) -> None:
    """Raise if ``output_dir`` already holds the evaluation of another dataset or split (audit A-4)."""
    summary_path = output_dir / "summary.json"
    if not summary_path.is_file():
        return
    try:
        previous = json.loads(summary_path.read_text(encoding="utf-8"))["traceability"]
        old_path, old_name = str(previous["dataset_path"]), str(previous["dataset_name"])
    except (KeyError, TypeError, ValueError):
        return  # not one of our summaries: nothing to compare with
    new_name = infer_dataset_name(dataset_path)
    # Older summaries stored only ``fold_0`` where the current name is ``<dataset>/fold_0``
    same_name = new_name == old_name or new_name.endswith(f"/{old_name}")
    if not same_name or infer_split(old_path) != infer_split(dataset_path):
        raise FileExistsError(
            f"{output_dir} already holds the evaluation of {old_name!r} ({old_path}); refusing to "
            f"overwrite it with {new_name!r}. Use another --output-dir."
        )


def infer_run_name(
    model_type: str,
    checkpoint: Path | None,
    predictions: Path | None,
    dataset_name: str,
) -> str:
    dataset_name = dataset_name.replace("/", "_")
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
    init_checkpoint: dict[str, Any] | None = None,
    postprocess_variant: str | None = None,
    run_info: dict[str, Any] | None = None,
    predictions_sha256: str | None = None,
) -> dict[str, Any]:
    n_shapes = len(adapter_result.records)
    gpu_name = adapter_result.gpu_name
    if not gpu_name and str(adapter_result.device).startswith("cuda"):
        gpu_name = detect_gpu_name()
    dedup_enabled = bool(eval_params.get("dedup_gt_planes", False))
    removed_per_shape = [int(r.gt_dedup_removed) for r in adapter_result.records]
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
            "predictions_sha256": predictions_sha256,
            "missing_external_ids": adapter_result.missing_external_ids,
            "extra_external_ids": adapter_result.extra_external_ids,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "init_checkpoint": (
                {k: init_checkpoint.get(k) for k in INIT_CHECKPOINT_FIELDS}
                if init_checkpoint
                else None
            ),
        },
        "run": {
            **{k: (run_info or {}).get(k) for k in RUN_FIELDS if k not in ("split", "predictions_sha256")},
            "split": infer_split(dataset_path),
        },
        "postprocess_variant": postprocess_variant,
        "gt_dedup": {
            "enabled": dedup_enabled,
            "planes_removed": int(sum(removed_per_shape)),
            "shapes_affected": int(sum(1 for n in removed_per_shape if n > 0)),
        },
        "hparams": adapter_result.hparams,
        "eval_params": eval_params,
        "postprocess_params": postprocess_params,
        "runtime": {
            "device": adapter_result.device,
            "gpu_name": gpu_name,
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
    dedup = summary.get("gt_dedup") or {}
    init_ckpt = tr.get("init_checkpoint") or {}
    # `--model-type external` rows keep the post-processing of origin (not just "external")
    src_pp = pp.get("source") or {}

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
        "postprocess_variant": _fmt(summary.get("postprocess_variant")),
        "dedup_gt_planes": bool(ev.get("dedup_gt_planes", False)),
        "gt_dedup_removed": int(dedup.get("planes_removed", 0)),
        "source_postprocess_mode": _fmt(src_pp.get("mode")),
        "source_post_conf_threshold": _fmt(src_pp.get("conf_threshold")),
        "source_dbscan_eps": _fmt(src_pp.get("dbscan_eps")),
        "source_dbscan_min_samples": _fmt(src_pp.get("dbscan_min_samples")),
        "source_cluster_rep": _fmt(src_pp.get("cluster_rep")),
        "source_postprocess_origin": _fmt(src_pp.get("origin")),
        **{k: _fmt(init_ckpt.get(k)) for k in INIT_CHECKPOINT_FIELDS},
        **{k: _fmt((summary.get("run") or {}).get(k)) for k in RUN_FIELDS if k != "predictions_sha256"},
        "predictions_sha256": _fmt(tr.get("predictions_sha256")),
    }


def _write_csv_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically rewrite ``csv_path`` with the current header, padding missing columns."""
    tmp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=EVALUATIONS_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, csv_path)


def append_evaluation_csv(csv_path: Path, row: dict[str, Any], *, on_duplicate: str = "error") -> str:
    """Add ``row``; returns ``"appended"``, ``"unchanged"`` or ``"replaced"``.

    Rows are unique by ``evaluation_key``. Repeating an evaluation with the same metrics is a no-op;
    with different metrics it raises, unless ``on_duplicate="replace"``.
    """
    if on_duplicate not in ("error", "replace"):
        raise ValueError(f"Invalid on_duplicate={on_duplicate!r}; expected 'error' or 'replace'.")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not (csv_path.exists() and csv_path.stat().st_size > 0):
        _write_csv_rows(csv_path, [row])
        return "appended"

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header, rows = list(reader.fieldnames or []), list(reader)
    # Older CSVs whose header is a strict prefix of the current schema are upgraded in place (old
    # rows get empty values for the new columns). Anything else is rejected.
    if EVALUATIONS_CSV_FIELDS[: len(header)] != header:
        raise ValueError(
            f"CSV schema mismatch in {csv_path}: existing header has "
            f"{len(header)} columns, expected {len(EVALUATIONS_CSV_FIELDS)}."
        )

    key = evaluation_key(row)
    duplicates = [i for i, old in enumerate(rows) if evaluation_key(old) == key]
    if duplicates:
        old = rows[duplicates[0]]
        if same_metrics(old, row):
            return "unchanged"
        if on_duplicate == "error":
            raise ValueError(
                f"{csv_path} already has this evaluation with different metrics: "
                f"{old['run_name']!r} on {old['dataset_name']!r} ({old['timestamp_utc']}). "
                "Pass --csv-on-duplicate replace to overwrite it."
            )
        rows[duplicates[0]] = row
        _write_csv_rows(csv_path, rows)
        return "replaced"

    if header != EVALUATIONS_CSV_FIELDS:
        _write_csv_rows(csv_path, [*rows, row])
        return "appended"
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        csv.DictWriter(fh, fieldnames=EVALUATIONS_CSV_FIELDS).writerow(row)
    return "appended"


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
        "--dedup-gt-planes",
        action="store_true",
        help=(
            "Merge duplicated GT planes (angle < 1 deg and same offset within epsilon-rate) before "
            "matching, to report with and without deduplication. Default: off (legacy behaviour)."
        ),
    )
    parser.add_argument(
        "--init-checkpoint-json",
        default=None,
        help=(
            "Fine-tuning provenance as inline JSON or a path to a JSON file with the "
            "init_checkpoint_* fields (sha256, epoch, global_step, val_loss, source_run, "
            "source_protocol); recorded in summary.json and evaluations.csv."
        ),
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
            "(default: auto -> 'mean', the paper's official policy for dbscan and slot_agg_nms). "
            "Pass '--cluster-rep max_conf' explicitly to reproduce historical results."
        ),
    )
    parser.add_argument(
        "--postprocess-grid",
        default=None,
        help=(
            "Comma-separated post-processing variants evaluated from ONE GPU forward, e.g. "
            "'dbscan+mean,dbscan+max_conf,slot_agg_nms+mean,none'. Each variant is MODE[+REP] "
            "(REP in max_conf|mean|medoid; default mean) and gets its own subfolder "
            "<output-dir>/<mode>_<rep>/ plus one evaluations.csv row. Shares --post-conf-threshold, "
            "--dbscan-eps and --dbscan-min-samples; dense checkpoints only."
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
        "--csv-on-duplicate",
        default="error",
        choices=("error", "replace"),
        help="What to do when --append-csv already has this evaluation with different metrics.",
    )
    parser.add_argument(
        "--protocol",
        default=None,
        help="Training protocol of the checkpoint (default: inferred from its run folder).",
    )
    parser.add_argument(
        "--allow-train-split",
        action="store_true",
        help="Allow evaluating on train.h5 (refused by default).",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help=(
            "Always on for valid.h5. "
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


def parse_postprocess_grid(spec: str) -> list[tuple[str, str]]:
    """Parse ``'dbscan+mean,dbscan+max_conf,none'`` into ``[(mode, cluster_rep), ...]``."""
    variants: list[tuple[str, str]] = []
    for raw in spec.replace(";", ",").split(","):
        token = raw.strip()
        if not token:
            continue
        mode, _, rep_name = token.partition("+")
        mode = mode.strip()
        rep_name = rep_name.strip() or DEFAULT_CLUSTER_REP
        if mode not in VALID_POSTPROCESS_MODES:
            raise ValueError(
                f"Invalid mode {mode!r} in --postprocess-grid; expected one of {VALID_POSTPROCESS_MODES}."
            )
        if rep_name not in VALID_CLUSTER_REPS:
            raise ValueError(
                f"Invalid cluster_rep {rep_name!r} in --postprocess-grid; expected one of {VALID_CLUSTER_REPS}."
            )
        if mode == "none":
            rep_name = DEFAULT_CLUSTER_REP  # unused by 'none'; normalised so 'none+x' cannot duplicate
        variant = (mode, rep_name)
        if variant in variants:
            raise ValueError(f"Duplicate variant {token!r} in --postprocess-grid.")
        variants.append(variant)
    if not variants:
        raise ValueError("--postprocess-grid must list at least one variant.")
    return variants


def postprocess_variant_label(mode: str, cluster_rep: str) -> str:
    return "none" if mode == "none" else f"{mode}_{cluster_rep}"


def _load_init_checkpoint(spec: str | None) -> dict[str, Any] | None:
    if not spec:
        return None
    candidate = Path(spec)
    try:
        is_file = candidate.is_file()
    except OSError:
        is_file = False
    raw = candidate.read_text(encoding="utf-8") if is_file else spec
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("--init-checkpoint-json must be a JSON object.")
    return {k: payload.get(k) for k in INIT_CHECKPOINT_FIELDS}


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = args.dataset.expanduser()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset HDF5 not found: {dataset_path}")
    split = infer_split(dataset_path)
    if split == "train" and not getattr(args, "allow_train_split", False):
        raise ValueError(
            f"{dataset_path} is the training split. Pass --allow-train-split if that is intended."
        )
    # Thresholds and post-processing may only be chosen on valid, so its predictions are always kept.
    save_predictions = bool(args.save_predictions) or split == "valid"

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
        "dedup_gt_planes": bool(getattr(args, "dedup_gt_planes", False)),
    }

    grid_spec = getattr(args, "postprocess_grid", None)
    grid_variants = parse_postprocess_grid(grid_spec) if grid_spec else None
    if grid_variants is not None:
        if model_type != "dense":
            raise ValueError("--postprocess-grid only applies to dense checkpoints.")
        if args.postprocess != "auto" or args.cluster_rep != "auto":
            raise ValueError(
                "--postprocess-grid already lists mode and cluster_rep per variant; "
                "do not combine it with explicit --postprocess/--cluster-rep."
            )

    output_root = args.output_dir.expanduser()
    for label in [postprocess_variant_label(m, r) for m, r in grid_variants or []] or [""]:
        _refuse_foreign_output(output_root / label, dataset_path)

    init_checkpoint = _load_init_checkpoint(getattr(args, "init_checkpoint_json", None))
    workers = parse_workers(str(args.workers))
    checkpoint_sha256: str | None = None
    if args.checkpoint is not None and not args.skip_sha256:
        checkpoint_sha256 = compute_file_sha256(args.checkpoint)

    source_predictions_sha256: str | None = None
    if model_type == "external":
        # Planes saved by this evaluator: recover the checkpoint that produced them.
        source_predictions_sha256 = compute_file_sha256(args.predictions)
        source = predictions_provenance(args.predictions, source_predictions_sha256)
        checkpoint_sha256 = source.get("checkpoint_sha256")
        run_info = dict(source.get("run") or {})
    else:
        run_info = checkpoint_provenance(args.checkpoint)
    if getattr(args, "protocol", None):
        run_info["protocol"] = args.protocol

    # ``results`` holds one (label, postprocess_params, adapter_result) per emitted run.
    results: list[tuple[str | None, dict[str, Any], AdapterRunResult]] = []

    if model_type == "dense":
        dense_kwargs = dict(
            eval_kwargs=eval_kwargs,
            device_str=args.device,
            batch_size=args.batch_size,
            workers=workers,
            amp_mode=args.amp,
            allow_tf32=args.tf32,
            max_shapes=args.max_shapes,
            save_predictions=save_predictions,
            show_progress=not args.quiet,
        )

        def _config(mode: str, rep: str) -> PostprocessConfig:
            return PostprocessConfig(
                mode=mode,
                conf_threshold=args.post_conf_threshold,
                dbscan_eps=args.dbscan_eps,
                dbscan_min_samples=args.dbscan_min_samples,
                cluster_rep=rep,
                dbscan_backend=args.dbscan_backend,
                normalize_normals_before_dbscan=args.normalize_before_dbscan,
            )

        if grid_variants is not None:
            configs = [_config(m, r) for m, r in grid_variants]
            grid_results = evaluate_dense_checkpoint_multi(
                args.checkpoint, dataset_path, post_configs=configs, **dense_kwargs
            )
            for cfg, res in zip(configs, grid_results):
                results.append(
                    (postprocess_variant_label(cfg.mode, cfg.cluster_rep), cfg.to_dict(), res)
                )
        else:
            resolved_postprocess = args.postprocess
            if resolved_postprocess == "auto":
                resolved_postprocess = "dbscan" if detected_head_type == "dense" else "none"
            resolved_cluster_rep = args.cluster_rep
            if resolved_cluster_rep == "auto":
                resolved_cluster_rep = DEFAULT_CLUSTER_REP
            post_config = _config(resolved_postprocess, resolved_cluster_rep)
            results.append(
                (
                    None,
                    post_config.to_dict(),
                    evaluate_dense_checkpoint(
                        args.checkpoint, dataset_path, post_config=post_config, **dense_kwargs
                    ),
                )
            )
    elif model_type == "pointnet_global":
        results.append(
            (
                None,
                {"mode": "none"},
                evaluate_pointnet_global_checkpoint(
                    args.checkpoint,
                    dataset_path,
                    eval_kwargs=eval_kwargs,
                    device_str=args.device,
                    batch_size=args.batch_size,
                    amp_mode=args.amp,
                    allow_tf32=args.tf32,
                    max_shapes=args.max_shapes,
                    save_predictions=save_predictions,
                    show_progress=not args.quiet,
                ),
            )
        )
    else:
        # Re-scoring of saved planes: keep the post-processing of origin instead of losing it.
        source_pp = load_source_postprocess(args.predictions)
        external_params: dict[str, Any] = {"mode": "external"}
        if source_pp is not None:
            external_params["source"] = source_pp
        results.append(
            (
                None,
                external_params,
                evaluate_external_predictions(
                    args.predictions,
                    dataset_path,
                    eval_kwargs=eval_kwargs,
                    max_shapes=args.max_shapes,
                    strict_ids=args.strict_external,
                    save_predictions=save_predictions,
                    show_progress=not args.quiet,
                ),
            )
        )

    dataset_name = infer_dataset_name(dataset_path)
    base_run_name = args.run_name or infer_run_name(
        model_type, args.checkpoint, args.predictions, dataset_name
    )
    git_commit, git_dirty = get_git_info()
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    runtime_config = {
        "batch_size": args.batch_size if model_type != "external" else None,
        "workers": workers if model_type == "dense" else 0,
        "amp": args.amp if model_type != "external" else "none",
        "tf32": bool(args.tf32) if model_type != "external" else False,
        "max_shapes": args.max_shapes,
    }
    if grid_variants is not None:
        runtime_config["postprocess_grid"] = [
            postprocess_variant_label(m, r) for m, r in grid_variants
        ]
        runtime_config["grid_single_forward"] = True

    summaries: dict[str, dict[str, Any]] = {}
    for label, postprocess_params, adapter_result in results:
        metrics = aggregate_results(
            adapter_result.records,
            exclude_categories=args.exclude_categories,
        )
        run_name = base_run_name if label is None else f"{base_run_name}__{label}"
        output_dir = output_root if label is None else output_root / label
        output_dir.mkdir(parents=True, exist_ok=True)
        predictions_sha256 = source_predictions_sha256
        if save_predictions:
            saved = save_predictions_npz(
                output_dir / "predictions.npz",
                adapter_result.saved_shape_ids,
                adapter_result.saved_planes,
                postprocess_params=postprocess_params if model_type != "external" else None,
            )
            predictions_sha256 = predictions_sha256 or compute_file_sha256(saved)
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
            runtime_config=runtime_config,
            git_commit=git_commit,
            git_dirty=git_dirty,
            timestamp_utc=timestamp_utc,
            init_checkpoint=init_checkpoint,
            postprocess_variant=label,
            run_info=run_info,
            predictions_sha256=predictions_sha256,
        )

        summary_path = output_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if args.save_per_shape:
            write_per_shape_csv(output_dir / "per_shape.csv", adapter_result.records)

        if args.append_csv is not None:
            csv_row = build_csv_row(summary, summary_path)
            csv_result = append_evaluation_csv(
                args.append_csv.expanduser(), csv_row, on_duplicate=args.csv_on_duplicate
            )

        if not args.quiet:
            print_report(summary)
            print(f"Saved summary to: {summary_path.resolve()}")
            if args.append_csv is not None:
                print(f"CSV row {csv_result}: {args.append_csv.expanduser().resolve()}")
        summaries[label or ""] = summary

    if grid_variants is None:
        return summaries[""]

    grid_payload = {
        "schema_version": "2.0",
        "single_forward": True,
        "variants": list(summaries.keys()),
        "headline": {
            label: {
                "all_mAP_standard": sm["metrics"]["all"]["mAP_standard"],
                "filtered_mAP_standard": sm["metrics"]["filtered"]["mAP_standard"],
                "filtered_exact_match_rate": sm["metrics"]["filtered"]["exact_match_rate"],
                "filtered_fp_per_shape": sm["metrics"]["filtered"]["fp_per_shape"],
                "summary_json": str((output_root / label / "summary.json").resolve()),
            }
            for label, sm in summaries.items()
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "grid_summary.json").write_text(
        json.dumps(grid_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {**grid_payload, "summaries": summaries}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
