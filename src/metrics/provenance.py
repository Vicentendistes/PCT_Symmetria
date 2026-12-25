"""Provenance and identity of one row of ``evaluations.csv`` (audit M-6).

Every value comes from evidence next to the checkpoint (``run_meta.json``, ``metrics.csv``,
``config_resolved.yaml``) or inside it. When there is no evidence the field stays ``None``:
an unknown value must never look like a known one.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

# Columns appended to ``evaluations.csv`` (schema v2.2). ``best_epoch`` is the epoch stored in the
# evaluated checkpoint; ``complete`` says whether training reached ``max_epochs`` or its early
# stopping (derived from metrics.csv, never from the ``state`` declared in status.json).
RUN_FIELDS = (
    "seed",
    "head_type",
    "best_epoch",
    "complete",
    "protocol",
    "split",
    "predictions_sha256",
)


def infer_split(dataset_path: str | Path) -> str:
    """``train`` / ``valid`` / ``test`` from the file name, or ``full`` for single-file datasets."""
    name = re.split(r"[\\/]", str(dataset_path))[-1]
    stem = name.rsplit(".", 1)[0].casefold()
    return stem if stem in ("train", "valid", "test") else "full"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def run_dir_of(checkpoint: str | Path) -> Path | None:
    """Run folder of a checkpoint (``<run>/checkpoints/x.ckpt`` or ``<run>/x.ckpt``)."""
    parent = Path(checkpoint).parent
    run_dir = parent.parent if parent.name == "checkpoints" else parent
    return run_dir if any((run_dir / f).is_file() for f in ("run_meta.json", "metrics.csv")) else None


def early_stopping_params(config: Mapping[str, Any]) -> dict[str, float] | None:
    """``{"patience", "min_delta"}`` of the EarlyStopping callback in a run config, if any."""
    for cb in ((config.get("trainer") or {}).get("callbacks") or []):
        if isinstance(cb, dict) and str(cb.get("class_path", "")).endswith("EarlyStopping"):
            init = cb.get("init_args") or {}
            return {
                "patience": int(init.get("patience", 3)),
                "min_delta": abs(float(init.get("min_delta", 0.0))),
            }
    return None


def training_complete(
    epochs: list[int],
    val_losses: list[float],
    *,
    max_epochs: int | None,
    early_stopping: Mapping[str, float] | None = None,
) -> bool | None:
    """Did training end on its own (all epochs, or early stopping triggered)? ``None`` = unknown."""
    if not epochs or max_epochs is None:
        return None
    if max(epochs) + 1 >= max_epochs:
        return True
    if early_stopping is None:
        return False
    best, wait = math.inf, 0
    for loss in val_losses:
        if loss < best - early_stopping["min_delta"]:
            best, wait = loss, 0
        else:
            wait += 1
    return wait >= early_stopping["patience"]


def run_completeness(run_dir: Path, *, config: Mapping[str, Any] | None = None) -> bool | None:
    """``training_complete`` of a run folder, reading ``metrics.csv`` and its resolved config."""
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.is_file():
        return None
    if config is None:
        config_path = run_dir / "config_resolved.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    by_epoch: dict[int, float] = {}
    with metrics_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("epoch") and row.get("val_loss"):
                by_epoch[int(float(row["epoch"]))] = float(row["val_loss"])  # resumed: keep the last
    epochs = sorted(by_epoch)
    max_epochs = (config.get("trainer") or {}).get("max_epochs") or _read_json(run_dir / "status.json").get(
        "max_epochs"
    )
    return training_complete(
        epochs,
        [by_epoch[e] for e in epochs],
        max_epochs=int(max_epochs) if max_epochs else None,
        early_stopping=early_stopping_params(config),
    )


def checkpoint_provenance(checkpoint: str | Path) -> dict[str, Any]:
    """``seed``, ``head_type``, ``best_epoch``, ``complete`` and ``protocol`` of a checkpoint."""
    import torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hparams = payload.get("hyper_parameters") or {}
    epoch = payload.get("epoch")
    run_dir = run_dir_of(checkpoint)
    meta = _read_json(run_dir / "run_meta.json") if run_dir else {}
    if meta:
        protocol = "paper_finetune" if meta.get("init_from_checkpoint") else "paper"
    elif "encoder_type" in hparams and "cent_mode" not in hparams:
        protocol = "tesis"  # ``cent_mode`` was introduced by the paper refactor
    else:
        protocol = None
    return {
        "seed": meta.get("seed"),
        "head_type": str(hparams.get("head_type", "dense")) if "encoder_type" in hparams else "global",
        "best_epoch": int(epoch) if isinstance(epoch, (int, float)) else None,
        "complete": run_completeness(run_dir) if run_dir else None,
        "protocol": protocol,
    }


def predictions_provenance(predictions: str | Path, predictions_sha256: str | None) -> dict[str, Any]:
    """Model behind an external predictions file, from the ``summary.json`` written next to it.

    Returns ``{"checkpoint_sha256": ..., "run": {...}}``, or ``{}`` when that summary is missing or
    describes a different ``predictions.npz``.
    """
    sibling = _read_json(Path(predictions).parent / "summary.json")
    trace = sibling.get("traceability") or {}
    recorded = trace.get("predictions_sha256")
    if not trace.get("checkpoint_sha256") or (recorded and recorded != predictions_sha256):
        return {}
    run = dict(sibling.get("run") or {})
    run.setdefault("head_type", (sibling.get("hparams") or {}).get("head_type"))
    return {"checkpoint_sha256": trace["checkpoint_sha256"], "run": run}


# ---------------------------------------------------------------------------
# Identity of a row
# ---------------------------------------------------------------------------

_KEY_FIELDS = (
    "dataset_name",
    "all_count",
    "angle_threshold_deg",
    "epsilon_rate",
    "eval_conf_threshold",
    "matching_mode",
    "dedup_gt_planes",
)
_POSTPROCESS_FIELDS = ("post_conf_threshold", "dbscan_eps", "dbscan_min_samples", "cluster_rep")


def _norm(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    if text.casefold() in ("true", "false"):
        return text.casefold()
    try:
        return repr(float(text))
    except ValueError:
        return text


def evaluation_key(row: Mapping[str, Any]) -> tuple[str, ...]:
    """What makes an evaluation unique: model + data + post-processing + matching criterion.

    A re-scoring of saved planes (``external``) counts as the post-processing that produced them, so
    it collides with the direct evaluation of the same checkpoint instead of duplicating it.
    """
    get = lambda name: _norm(row.get(name))  # noqa: E731
    external = get("postprocess_mode") == "external"
    prefix = "source_" if external and get("source_postprocess_mode") else ""
    mode = get(f"{prefix}postprocess_mode")
    # ``none`` ignores the clustering parameters, but some rows still list their defaults
    used = _POSTPROCESS_FIELDS[:1] if mode == "none" else _POSTPROCESS_FIELDS
    identity = get("checkpoint_sha256") or get("predictions_sha256") or f"run:{get('run_name')}"
    values = {name: get(name) for name in _KEY_FIELDS}
    values["dedup_gt_planes"] = values["dedup_gt_planes"] or "false"  # column added later; default off
    if external:  # planes were already filtered by confidence when they were saved
        values["eval_conf_threshold"] = values["eval_conf_threshold"] or get(f"{prefix}post_conf_threshold")
    return (identity, mode, *(get(f"{prefix}{f}") for f in used), *values.values())


def same_metrics(a: Mapping[str, Any], b: Mapping[str, Any], *, tol: float = 1e-9) -> bool:
    """True when both rows report the same accuracy metrics (costs and timings are ignored)."""
    names = [k for k in b if k.startswith(("all_", "filtered_"))]
    for name in names:
        x, y = _norm(a.get(name)), _norm(b.get(name))
        if x == y:
            continue
        try:
            if abs(float(x) - float(y)) > tol:
                return False
        except ValueError:
            return False
    return True
