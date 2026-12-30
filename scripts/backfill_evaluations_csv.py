"""Fill the provenance columns of ``evaluations.csv`` in rows written before schema v2.2 (audit M-6).

Metrics are never touched. Only empty cells are filled, always from evidence:

- ``checkpoint_sha256`` of 3/5 degree re-scorings: the 1 degree row of the same evaluation, checked
  against the ``summary.json`` of that row. Same source for ``source_*`` when it was not recorded.
- ``best_epoch``: stored inside the checkpoint (located by SHA-256: backup manifest or local logs).
- ``complete`` / ``seed`` / ``protocol``: training records in ``resultados_entrenamiento/``. Thesis
  runs: epoch and early-stopping counter of their ``last.ckpt``; seed 13 unless the folder says other.
- ``head_type`` / ``predictions_sha256``: the ``summary.json`` and ``predictions.npz`` of the row.

``dataset_name`` values such as ``fold_0`` are rewritten as ``<dataset>/fold_0``, so the seeds of a
fold can be grouped. Running it again changes nothing.

Usage: python scripts/backfill_evaluations_csv.py --logs-root <repo>/logs [--write]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.metrics.evaluate import EVALUATIONS_CSV_FIELDS, _write_csv_rows  # noqa: E402
from src.metrics.provenance import (  # noqa: E402
    checkpoint_provenance,
    evaluation_key,
    infer_split,
    run_completeness,
)
from src.utils.traceability import file_sha256  # noqa: E402

CSV_PATH = REPO / "resultados_evaluacion" / "paper" / "evaluations.csv"
TRAINING = REPO / "resultados_entrenamiento"
THESIS_MAX_EPOCHS = 200
# E21 of the thesis: version_3, epoch 150, read on relela-06 by the 2026-12-19 audit
# (paper_hub/auditoria_carril6/resultados_tareas_carril6.md). No local copy, so whether that
# training finished stays unknown.
NOT_LOCAL = {
    "f00d63d31b89e2f0c0571ced2614f1a26561300f262911807303da0d073905a4": {
        "seed": 13, "head_type": "dense", "best_epoch": 150, "complete": None, "protocol": "tesis",
    },
}
FINETUNE_CONFIGS = {
    "E20_shapenet_ft": REPO / "configs/paper/finetune/e20_shapenet_ft.yaml",
    "E20_shapenet_scratch": REPO / "configs/paper/finetune/e20_shapenet_scratch.yaml",
}


def locate_checkpoints(logs_root: Path) -> dict[str, str]:
    """SHA-256 -> path relative to ``logs/``: backup manifest + local runs not backed up yet."""
    with (TRAINING / "checkpoint_backup_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        found = {r["sha256"]: r["path"].replace("\\", "/") for r in csv.DictReader(fh)}
    known = set(found.values())
    runs = [
        *logs_root.glob("paper_*/*/seed_*/checkpoints/best.ckpt"),
        *logs_root.glob("paper_*/*/*/seed_*/checkpoints/best.ckpt"),
        *logs_root.glob("relela/*/*/checkpoints/best-*.ckpt"),
    ]
    for ckpt in sorted(runs):
        rel = ckpt.relative_to(logs_root).as_posix()
        if rel not in known:
            found[file_sha256(ckpt)] = rel
    alt_root = logs_root.parent / "resultados_entrenamiento"
    if alt_root.is_dir():
        alt_runs = [
            *alt_root.glob("paper_*/*/seed_*/checkpoints/best.ckpt"),
            *alt_root.glob("paper_*/*/*/seed_*/checkpoints/best.ckpt"),
        ]
        for ckpt in sorted(alt_runs):
            rel = ckpt.relative_to(alt_root).as_posix()
            if rel not in known:
                found[file_sha256(ckpt)] = rel
    return found


def index_summaries() -> dict[tuple[str, str], Path]:
    out: dict[tuple[str, str], Path] = {}
    for path in (REPO / "resultados_evaluacion" / "paper").rglob("summary.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "timestamp_utc" in payload:
            key = (payload["timestamp_utc"], payload["run_name"])
            assert key not in out, f"{path} and {out[key]} are the same evaluation"
            out[key] = path
    return out


def thesis_complete(run_dir: Path) -> bool:
    import torch

    state = torch.load(run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    stopping = [v for k, v in (state.get("callbacks") or {}).items() if k.startswith("EarlyStopping")]
    return state["epoch"] + 1 >= THESIS_MAX_EPOCHS or any(s["wait_count"] >= s["patience"] for s in stopping)


def describe_checkpoint(rel_path: str, logs_root: Path) -> dict[str, Any]:
    ckpt = logs_root / rel_path
    if not ckpt.is_file():
        alt = logs_root.parent / "resultados_entrenamiento" / rel_path
        if alt.is_file():
            ckpt = alt
    info = checkpoint_provenance(ckpt)
    parts = Path(rel_path).parts
    if parts[0].startswith("paper_"):
        run_rel = Path(*parts[:-2]) if parts[-2] == "checkpoints" else Path(*parts[:-1])
        record = TRAINING / run_rel
        meta = json.loads((record / "run_meta.json").read_text(encoding="utf-8"))
        info["seed"] = meta["seed"]
        info["protocol"] = "paper_finetune" if meta.get("init_from_checkpoint") else "paper"
        config = None
        for prefix, cfg in FINETUNE_CONFIGS.items():
            if meta["exp_id"].startswith(prefix) and not (record / "config_resolved.yaml").is_file():
                config = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        info["complete"] = run_completeness(record, config=config)
    elif "santelices" in rel_path:
        info["protocol"] = "santelices"  # 10 epochs in configs/paper/baselines; seed not recorded
        info["complete"] = info["best_epoch"] + 1 >= 10
    else:
        seed = re.search(r"-seed(\d+)/", rel_path)
        info["seed"] = int(seed.group(1)) if seed else 13
        info["protocol"] = "tesis"
        info["complete"] = thesis_complete(ckpt.parents[1])
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs-root", type=Path, required=True, help="logs/ folder that holds the checkpoints")
    parser.add_argument("--write", action="store_true", help="Rewrite the CSV (default: only report)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    with CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
        rows = [{k: r.get(k) or "" for k in EVALUATIONS_CSV_FIELDS} for r in csv.DictReader(fh)]
    located, summaries = locate_checkpoints(args.logs_root), index_summaries()
    by_name = {(r["run_name"], r["dataset_name"]): r for r in rows}
    checkpoints: dict[str, dict[str, Any]] = dict(NOT_LOCAL)
    filled: dict[str, int] = {}

    def fill(row: dict[str, Any], name: str, value: Any) -> None:
        if value is None or value == "" or row[name] != "":
            return
        row[name] = str(value)
        filled[name] = filled.get(name, 0) + 1

    for row in rows:
        where = f"{row['run_name']} / {row['dataset_name']}"
        summary_path = summaries[(row["timestamp_utc"], row["run_name"])]
        npz = summary_path.parent / "predictions.npz"

        if not row["checkpoint_sha256"]:
            src_mode = row["source_postprocess_mode"]
            if row["model_type"] == "external" and src_mode.startswith(("fast_", "geometric_", "hybrid_", "reflective_icp")):
                proto = "external_hybrid" if src_mode.startswith(("hybrid_", "reflective_icp")) else "external_baseline"
                fill(row, "protocol", proto)
                fill(row, "complete", True)
                fill(row, "split", infer_split(row["dataset_path"]))
                continue
            source = by_name[(re.sub(r"_[35]deg$", "_1deg", row["run_name"]), row["dataset_name"])]
            assert source is not row and source["checkpoint_sha256"], where
            source_summary = summaries[(source["timestamp_utc"], source["run_name"])]
            recorded = json.loads(source_summary.read_text(encoding="utf-8"))["traceability"]["checkpoint_sha256"]
            assert recorded == source["checkpoint_sha256"], where
            fill(row, "checkpoint_sha256", recorded)
            if not row["source_postprocess_mode"]:  # otherwise max_conf and mean look the same
                fill(row, "source_postprocess_mode", source["postprocess_mode"])
                for name in ("post_conf_threshold", "dbscan_eps", "dbscan_min_samples", "cluster_rep"):
                    fill(row, f"source_{name}", source[name])
                fill(row, "source_postprocess_origin", "backfill")
            npz = source_summary.parent / "predictions.npz"

        sha = row["checkpoint_sha256"]
        if sha not in checkpoints:
            assert sha in located, f"{where}: checkpoint {sha[:8]} not found"
            checkpoints[sha] = describe_checkpoint(located[sha], args.logs_root)
        for name in ("seed", "head_type", "best_epoch", "complete", "protocol"):
            fill(row, name, checkpoints[sha][name])
        fill(row, "split", infer_split(row["dataset_path"]))
        if npz.is_file():
            fill(row, "predictions_sha256", file_sha256(npz))

    for row in rows:
        if re.fullmatch(r"fold_\d+", row["dataset_name"]):
            dataset = re.split(r"[\\/]", row["dataset_path"])[-3]
            row["dataset_name"] = f"{dataset}/{row['dataset_name']}"
            filled["dataset_name"] = filled.get("dataset_name", 0) + 1

    keys = [evaluation_key(r) for r in rows]
    repeated = [r["run_name"] for r, k in zip(rows, keys) if keys.count(k) > 1]
    print(f"rows={len(rows)} filled={filled}")
    for name in ("checkpoint_sha256", "seed", "head_type", "best_epoch", "complete", "protocol", "split", "predictions_sha256"):
        empty = sorted({r["run_name"] for r in rows if r[name] == ""})
        print(f"  {name}: {len(empty)} runs without evidence {empty[:3]}")
    print("incomplete runs:", sorted({r["run_name"] for r in rows if r["complete"] == "False"}))
    print("repeated keys:", repeated)
    if repeated:
        return 1
    if args.write:
        _write_csv_rows(CSV_PATH, rows)
        print(f"written {CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
