"""Shared traceability helpers for the runner (`scripts/run_experiment.py`) and the evaluator.

Kept dependency-light: ``torch`` is imported lazily and only where needed.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

# Basenames that say nothing about *which* dataset they are (e.g. ``fold_0/test.h5``).
_GENERIC_DATASET_NAME_RE = re.compile(
    r"^(fold[_-]?\d+|split[_-]?\d+|test|train|val|valid|validation|data|dataset)$",
    re.IGNORECASE,
)

INIT_CHECKPOINT_FIELDS = (
    "init_checkpoint_sha256",
    "init_checkpoint_epoch",
    "init_checkpoint_global_step",
    "init_checkpoint_val_loss",
    "init_checkpoint_source_run",
    "init_checkpoint_source_protocol",
)


def is_generic_dataset_name(name: str) -> bool:
    return bool(_GENERIC_DATASET_NAME_RE.match(name.strip()))


def git_head_and_dirty(repo_dir: str | Path, *, short: int | None = None) -> tuple[str, bool]:
    """Return ``(commit, dirty)``. ``dirty`` only reflects *tracked* modifications.

    Untracked files (notebooks, screenshots, result folders) do not make a run's code
    dirty, so ``--untracked-files=no`` is used. Raises on git failure (callers decide
    their own fallback).
    """
    rev_cmd = ["git", "rev-parse"] + ([f"--short={short}"] if short else []) + ["HEAD"]
    commit = subprocess.check_output(
        rev_cmd, cwd=str(repo_dir), stderr=subprocess.DEVNULL, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=str(repo_dir),
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
    return commit, bool(status)


def detect_gpu_name(device_index: int = 0) -> str | None:
    """Best-effort real GPU name (torch first, ``nvidia-smi`` as fallback).

    Returns ``None`` when no GPU can be found. Never raises: Colab and containers often
    lack ``nvidia-smi`` or expose the device only through torch.
    """
    try:
        import torch

        if torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(device_index)).strip()
            if name:
                return name
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(int(device_index)),
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=8,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        if first:
            return first
    except Exception:
        pass
    return None


def file_sha256(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _as_float(value: Any) -> float | None:
    try:
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except (TypeError, ValueError):
        return None


# Hyper-parameters that define the training protocol of an init checkpoint. Thesis checkpoints
# predate ``cent_mode``/``head_type``: absent keys mean the LightningSymmetryModel defaults.
_PROTOCOL_HPARAMS = (
    "encoder_type",
    "num_oa_layers",
    "w_rsd",
    "use_conf_logits",
    "head_type",
    "cent_mode",
    "encoder_pooling",
)
# "native" = the encoder's own pooling (PCT family: weighted, PointNet: max).
_PROTOCOL_DEFAULTS = {"head_type": "dense", "cent_mode": "origin", "encoder_pooling": "native"}


def _describe_protocol(hparams: dict[str, Any], ckpt_path: Path) -> str | None:
    """Best-effort protocol string from hyper-parameters (+ precision from a sibling config)."""
    if not hparams:
        return None
    bits = [f"{k}={hparams[k]}" for k in _PROTOCOL_HPARAMS if k in hparams]
    bits += [
        f"{k}={v} (default; absent in ckpt)"
        for k, v in _PROTOCOL_DEFAULTS.items()
        if k not in hparams
    ]
    resolved = ckpt_path.resolve()
    if resolved.parent.name == "checkpoints":
        cfg = resolved.parent.parent / "config_resolved.yaml"
        if cfg.is_file():
            try:
                import yaml

                precision = ((yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("trainer") or {}).get(
                    "precision"
                )
                if precision:
                    bits.append(f"precision={precision}")
            except Exception:
                pass
    return "; ".join(bits)


def inspect_init_checkpoint(
    ckpt_path: str | Path,
    *,
    source_run: str | None = None,
    source_protocol: str | None = None,
) -> dict[str, Any]:
    """Describe a checkpoint used to initialise fine-tuning (``--init-from-checkpoint``).

    Returns a dict with exactly the ``INIT_CHECKPOINT_FIELDS`` keys.
    ``source_run`` / ``source_protocol`` take explicit values when given; otherwise they are
    derived best-effort from the checkpoint's neighbours (``run_meta.json``) and its
    hyper-parameters.
    """
    import torch

    path = Path(ckpt_path).expanduser()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        payload = {}

    val_loss: float | None = None
    for key, state in (payload.get("callbacks") or {}).items():
        if str(key).startswith("ModelCheckpoint") and isinstance(state, dict):
            val_loss = _as_float(state.get("current_score"))
            if val_loss is None:
                val_loss = _as_float(state.get("best_model_score"))
            break

    hparams = payload.get("hyper_parameters") or {}

    if source_run is None:
        run_dir = path.resolve().parent.parent if path.resolve().parent.name == "checkpoints" else None
        meta_file = run_dir / "run_meta.json" if run_dir is not None else None
        if meta_file is not None and meta_file.is_file():
            try:
                source_run = json.loads(meta_file.read_text(encoding="utf-8")).get("run_id")
            except (OSError, ValueError):
                source_run = None
        if source_run is None and run_dir is not None:
            source_run = str(run_dir)
        if source_run is None:
            source_run = str(path.resolve())

    if source_protocol is None:
        source_protocol = _describe_protocol(hparams, path)

    epoch = payload.get("epoch")
    step = payload.get("global_step")
    return {
        "init_checkpoint_sha256": file_sha256(path),
        "init_checkpoint_epoch": int(epoch) if isinstance(epoch, (int, float)) else None,
        "init_checkpoint_global_step": int(step) if isinstance(step, (int, float)) else None,
        "init_checkpoint_val_loss": val_loss,
        "init_checkpoint_source_run": source_run,
        "init_checkpoint_source_protocol": source_protocol,
    }
