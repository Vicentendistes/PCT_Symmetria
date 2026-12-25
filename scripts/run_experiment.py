"""Reproducible, crash-tolerant MLOps experiment runner for RELELA and local runs.

Implements the exact file contracts shared with `relela-bot`:
  - `config_resolved.yaml` (immutable resolved training config)
  - `run_meta.json`        (traceability, git commit, hostname, GPU, hub sync status)
  - `status.json`          (atomic heartbeat for Telegram /status and watchdog alerts)
  - `metrics.csv`          (1 row per epoch for Telegram /plot)
  - `checkpoints/best.ckpt` & rotating `checkpoints/last.ckpt` (cleaned only after eval + hub sync)
  - `eval/<dataset>/summary.json` (via Carril 2's unified evaluator `src.metrics.evaluate`)

Resilience & FMEA guards:
  - Hard blacklist: refuses `relela-08` GPU 0 unconditionally.
  - Pre-flight check: verifies disk >= 20 GB and live `nvidia-smi` health/temperature.
  - Automatic local HDF5 cache (`~/paper_cache/<dataset>`) with POSIX `flock` + `.ready` marker.
  - Non-blocking periodic backup of `last.ckpt` every ~60 min to redundant hubs via hardlink + rsync.
  - Smart `--resume auto` validating checkpoint readability and picking highest `global_step`.
  - Redundant hub failover (`relela-03` primary -> `relela-06` secondary); never fails a run on hub outage.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.traceability import (  # noqa: E402
    INIT_CHECKPOINT_FIELDS,
    detect_gpu_name,
    git_head_and_dirty,
    inspect_init_checkpoint,
    is_generic_dataset_name,
)

SCHEMA_VERSION = 1

# Hardcoded hardware blacklist shared with relela-bot
HARD_BLOCKED_GPUS: dict[tuple[str, int], str] = {
    ("relela-08", 0): "PROHIBIDA: fallo crónico hardware/driver que reinicia todo relela-08 en ~5 min.",
}

METRICS_CSV_FIELDS = [
    "epoch",
    "train_loss",
    "val_loss",
    "lr",
    "epoch_sec",
    "it_per_sec",
    "peak_vram_gb",
    "train_loss_conf",
    "train_loss_vec",
    "train_loss_cent",
    "train_loss_rsd",
    "val_loss_conf",
    "val_loss_vec",
    "val_loss_cent",
    "val_loss_rsd",
    "grad_norm",
    "grad_norm_max",
    "amp_nonfinite_steps",
]
# Optional per-epoch metrics copied from trainer.callback_metrics when present.
EXTRA_METRIC_KEYS = METRICS_CSV_FIELDS[7:]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sanitize_token(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("_") or "unnamed"


def make_run_id(exp_id: str, seed: int) -> str:
    return f"{sanitize_token(exp_id)}/seed_{int(seed)}"


def make_tmux_session(exp_id: str, seed: int) -> str:
    safe_exp = re.sub(r"[^A-Za-z0-9_-]+", "_", exp_id.strip()).strip("_") or "exp"
    return f"paper_{safe_exp}_s{int(seed)}"[:48]


def short_hostname() -> str:
    return socket.gethostname().strip().lower().split(".")[0]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")


def atomic_write_yaml(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))


def get_git_info(repo_dir: Path = REPO_ROOT) -> tuple[str, bool]:
    """Return (short_commit, dirty). ``dirty`` ignores untracked files (notebooks, results...)."""
    try:
        commit, dirty = git_head_and_dirty(repo_dir, short=12)
        return (commit or "unknown", dirty)
    except Exception:
        return ("unknown", False)


@dataclass
class RunMeta:
    exp_id: str
    seed: int
    hostname: str
    gpu_index: int
    run_id: str = ""
    schema_version: int = SCHEMA_VERSION
    git_commit: str = "unknown"
    git_dirty: bool = False
    gpu_name: str = "unknown"
    num_params: int | None = None
    dataset_name: str = "unknown"
    resumed_from: str | None = None
    init_from_checkpoint: str | None = None
    precision: str | None = None
    # Fine-tuning provenance (only set when --init-from-checkpoint is actually used)
    init_checkpoint_sha256: str | None = None
    init_checkpoint_epoch: int | None = None
    init_checkpoint_global_step: int | None = None
    init_checkpoint_val_loss: float | None = None
    init_checkpoint_source_run: str | None = None
    init_checkpoint_source_protocol: str | None = None
    launched_by: str = "manual"
    start_utc: str = field(default_factory=utc_now_iso)
    end_utc: str | None = None
    total_wall_sec: float | None = None
    hub_synced: bool = False
    hub_target: str | None = None
    env: dict[str, Any] | None = None
    dataset_fingerprint: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = make_run_id(self.exp_id, self.seed)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunStatus:
    exp_id: str
    seed: int
    hostname: str
    gpu_index: int
    state: str
    run_id: str = ""
    schema_version: int = SCHEMA_VERSION
    tmux_session: str = ""
    pid: int | None = None
    epoch: int = 0
    max_epochs: int = 0
    global_step: int = 0
    train_loss: float | None = None
    val_loss: float | None = None
    best_val_loss: float | None = None
    best_epoch: int | None = None
    lr: float | None = None
    it_per_sec: float | None = None
    epoch_sec: float | None = None
    peak_vram_gb: float | None = None
    eta_sec: float | None = None
    last_error: str | None = None
    hub_synced: bool | None = None
    updated_utc: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = make_run_id(self.exp_id, self.seed)
        if not self.tmux_session:
            self.tmux_session = make_tmux_session(self.exp_id, self.seed)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_tmux_session(exp_id: str, seed: int) -> str:
    if os.environ.get("TMUX"):
        try:
            name = subprocess.check_output(
                ["tmux", "display-message", "-p", "#S"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if name:
                return name
        except Exception:
            pass
    return make_tmux_session(exp_id, seed)


# ---------------------------------------------------------------------------
# Pre-flight safety guards
# ---------------------------------------------------------------------------


def check_hard_blacklist(hostname: str, gpu_index: int) -> None:
    key = (hostname.strip().lower().split(".")[0], int(gpu_index))
    if key in HARD_BLOCKED_GPUS:
        raise RuntimeError(f"Bloqueo duro de seguridad en {key[0]}:GPU {key[1]} — {HARD_BLOCKED_GPUS[key]}")


def pin_visible_gpu(gpu_index: int, env: Any = None) -> str | None:
    """Make `--gpu` the only GPU this process can see; return an error message on conflict.

    The Trainer always uses `devices=[0]`, so without the mask `--gpu 1` passes the pre-flight of
    GPU 1 and then trains on GPU 0. Inside a SLURM job the scheduler owns CUDA_VISIBLE_DEVICES
    (our jobs pass `--gpu 0` whatever GPU they were given), so it is never touched there.
    """
    env = os.environ if env is None else env
    if gpu_index < 0 or env.get("SLURM_JOB_ID"):
        return None
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # same numbering as nvidia-smi
        return None
    if visible.strip() == str(int(gpu_index)):
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        return None
    return (
        f"--gpu {gpu_index} no coincide con CUDA_VISIBLE_DEVICES={visible!r}: se revisaría una GPU y se "
        "usaría otra. Deja la variable sin definir o ponle el mismo índice."
    )


def check_free_disk_gb(target_path: Path, min_free_gb: float) -> float:
    probe = target_path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(str(probe))
    free_gb = usage.free / (1024.0**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Espacio libre insuficiente en {probe}: {free_gb:.1f} GB (< mínimo {min_free_gb:.1f} GB)."
        )
    return free_gb


def query_local_gpu_health(gpu_index: int) -> tuple[str, int, int, int | None]:
    """Return (gpu_name, vram_used_mib, util_pct, temp_c) via nvidia-smi for physical gpu_index."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(int(gpu_index)),
            "--query-gpu=name,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        stderr=subprocess.STDOUT,
        text=True,
        timeout=8,
    ).strip()
    cols = [c.strip() for c in out.splitlines()[0].split(",")]
    if len(cols) < 4:
        raise RuntimeError(f"Salida nvidia-smi inesperada: {out}")
    name = cols[0]
    try:
        vram_used = int(float(cols[1]))
        util_pct = int(float(cols[2]))
    except ValueError as err:
        raise RuntimeError(f"GPU {gpu_index} en estado anómalo en nvidia-smi: {out}") from err
    try:
        temp_c: int | None = int(float(cols[3]))
    except ValueError:
        temp_c = None
    return (name, vram_used, util_pct, temp_c)


def run_preflight(
    *,
    hostname: str,
    gpu_index: int,
    run_dir: Path,
    config_path: Path,
    min_free_gb: float = 20.0,
    max_idle_vram_mib: int = 500,
    max_idle_temp_c: int = 55,
    skip_gpu_check: bool = False,
) -> str:
    """Run mandatory pre-flight checks and return GPU name."""
    check_hard_blacklist(hostname, gpu_index)
    if not config_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")
    check_free_disk_gb(run_dir, min_free_gb=min_free_gb)

    if skip_gpu_check or gpu_index < 0:
        return "cpu"

    gpu_name, vram_used, util_pct, temp_c = query_local_gpu_health(gpu_index)
    if vram_used >= max_idle_vram_mib or util_pct >= 15:
        raise RuntimeError(
            f"GPU {gpu_index} ({gpu_name}) aparece ocupada en pre-flight ({vram_used} MiB, {util_pct}%)."
        )
    if temp_c is not None and temp_c >= max_idle_temp_c:
        raise RuntimeError(
            f"GPU {gpu_index} ({gpu_name}) está caliente ({temp_c}°C >= {max_idle_temp_c}°C; posible falso libre en pausa)."
        )
    return gpu_name


# ---------------------------------------------------------------------------
# Local HDF5 dataset cache with flock
# ---------------------------------------------------------------------------


def _acquire_file_lock(lock_path: Path, *, exclusive: bool) -> Any:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        import fcntl

        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(handle.fileno(), mode)
    except ImportError:
        pass  # Windows local dev/tests
    return handle


def _release_file_lock(handle: Any) -> None:
    if handle is None:
        return
    try:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass
    try:
        handle.close()
    except OSError:
        pass


def save_git_diff(dest: Path, repo_dir: Path = REPO_ROOT) -> None:
    """Store uncommitted tracked changes so a run on a dirty tree stays reproducible."""
    try:
        diff = subprocess.run(
            ["git", "-C", str(repo_dir), "diff", "HEAD", "--binary"],
            capture_output=True,
            check=True,
            timeout=60,
        ).stdout
        if diff:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(diff)
    except Exception as err:  # never block a run for bookkeeping
        print(f"[WARN] no se pudo guardar git_diff.patch: {err}", file=sys.stderr)


def dataset_fingerprint(dataset_dir: Path) -> dict[str, Any] | None:
    """Size + SHA-256 of each .h5 in the dataset folder (cached next to the data).

    The hash is computed once per file version; the sidecar ``.fingerprint.json`` is
    keyed by (size, mtime_ns), so later runs only stat the files. Best effort: any error
    returns None and the run continues.
    """
    import hashlib

    try:
        sidecar = dataset_dir / ".fingerprint.json"
        try:
            cached = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = {}
        files: dict[str, Any] = {}
        changed = False
        for path in sorted(dataset_dir.glob("*.h5")):
            st = path.stat()
            prev = cached.get(path.name) or {}
            if prev.get("size") == st.st_size and prev.get("mtime_ns") == st.st_mtime_ns and prev.get("sha256"):
                files[path.name] = prev
                continue
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 << 20), b""):
                    digest.update(chunk)
            files[path.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest.hexdigest()}
            changed = True
        if not files:
            return None
        if changed:
            try:
                atomic_write_json(sidecar, files)
            except OSError:
                pass  # read-only dataset folder: recompute next time
        return {name: {"size": v["size"], "sha256": v["sha256"]} for name, v in files.items()}
    except Exception as err:
        print(f"[WARN] no se pudo calcular la huella del dataset: {err}", file=sys.stderr)
        return None


def _expected_h5_files(src_dir: Path) -> dict[str, int]:
    return {p.name: p.stat().st_size for p in sorted(src_dir.glob("*.h5")) if p.is_file()}


def _is_cache_ready(cache_dir: Path, expected_sizes: dict[str, int] | None = None) -> bool:
    ready_file = cache_dir / ".ready"
    if not ready_file.is_file():
        return False
    try:
        meta = json.loads(ready_file.read_text(encoding="utf-8"))
        files: dict[str, int] = meta.get("files", {})
    except (OSError, ValueError):
        return False
    if not files:
        return False
    for name, size in files.items():
        p = cache_dir / name
        if not p.is_file() or p.stat().st_size != size:
            return False
    if expected_sizes:
        for name, size in expected_sizes.items():
            if files.get(name) != size:
                return False
    return True


def dataset_cache_key(dataset_arg: str) -> str:
    """Cache folder name for a dataset argument.

    Plain names (``Symmetria-Hard-100k-preproc``) are unchanged. When the final folder is
    generic (``fold_0``, ``split1``...) and exists locally, the parent folder is prefixed
    (``ShapeNet_Symmetry_850-folds/fold_0``) so ``fold_0/1/2`` never share a cache entry.
    """
    raw_path = Path(dataset_arg).expanduser()
    if raw_path.is_dir():
        name = raw_path.name
        parent = raw_path.resolve().parent.name
        if parent and is_generic_dataset_name(name):
            return f"{parent}/{name}"
        return name
    return dataset_arg.strip().strip("/")


def locate_dataset(dataset_arg: str, *, cache_root: Path, data_root: Path) -> Path:
    """Read-only counterpart of `prepare_local_dataset_cache` (for --dry-run): no copy, no lock."""
    raw_path = Path(dataset_arg).expanduser()
    dataset_name = dataset_cache_key(dataset_arg)
    src_dir = raw_path if raw_path.is_dir() else (data_root / dataset_name)
    dst_dir = cache_root.expanduser() / dataset_name
    if src_dir.is_dir() and any(src_dir.glob("*.h5")):
        return src_dir
    if _is_cache_ready(dst_dir):
        return dst_dir
    raise FileNotFoundError(f"No se encontró el dataset {dataset_name!r} ni en caché ({dst_dir}) ni en {src_dir}.")


def prepare_local_dataset_cache(
    dataset_arg: str,
    *,
    cache_root: Path,
    data_root: Path,
) -> tuple[Path, bool]:
    """Ensure dataset HDF5s exist locally and return (local_dataset_dir, used_cache).

    - If `dataset_arg` is already an existing local directory (outside `/data`), use it directly.
    - Otherwise copy from `<data_root>/<dataset_name>` into `<cache_root>/<dataset_name>` under `flock`.
    """
    raw_path = Path(dataset_arg).expanduser()
    if raw_path.is_dir() and not str(raw_path.resolve()).startswith("/data/"):
        return (raw_path.resolve(), False)

    dataset_name = dataset_cache_key(dataset_arg)
    src_dir = raw_path if raw_path.is_dir() else (data_root / dataset_name)
    dst_dir = cache_root.expanduser() / dataset_name
    lock_file = cache_root.expanduser() / f".{sanitize_token(dataset_name)}.lock"

    expected_sizes = _expected_h5_files(src_dir) if src_dir.is_dir() else None

    # Fast path WITHOUT the exclusive lock: sibling runs on the same node hold a shared lock on this cache for
    # their whole lifetime, so a blocking LOCK_EX here would deadlock a second run behind a healthy first one.
    # `.ready` is written last (atomically) under the exclusive lock, so a ready cache is complete.
    if _is_cache_ready(dst_dir, expected_sizes=expected_sizes):
        return (dst_dir, True)

    lock_h = _acquire_file_lock(lock_file, exclusive=True)
    try:
        if _is_cache_ready(dst_dir, expected_sizes=expected_sizes):
            return (dst_dir, True)

        if not src_dir.is_dir():
            raise FileNotFoundError(
                f"No se encontró el dataset {dataset_name!r} ni en caché ({dst_dir}) ni en {src_dir}."
            )

        dst_dir.mkdir(parents=True, exist_ok=True)
        h5_files = sorted(src_dir.glob("*.h5"))
        if not h5_files:
            raise FileNotFoundError(f"No hay archivos .h5 en {src_dir}")

        if shutil.which("rsync"):
            cmd = [
                "rsync",
                "-a",
                "--delay-updates",
                "--include=*.h5",
                "--exclude=*",
                f"{str(src_dir).rstrip('/')}/",
                f"{str(dst_dir).rstrip('/')}/",
            ]
            if shutil.which("timeout"):
                cmd = ["timeout", "-k", "3", "240", *cmd]
            subprocess.run(cmd, check=True)
        else:
            for src_file in h5_files:
                tmp_dst = dst_dir / f".{src_file.name}.tmp"
                shutil.copy2(src_file, tmp_dst)
                os.replace(tmp_dst, dst_dir / src_file.name)

        copied_sizes = _expected_h5_files(dst_dir)
        atomic_write_json(
            dst_dir / ".ready",
            {"dataset": dataset_name, "source": str(src_dir), "files": copied_sizes, "updated_utc": utc_now_iso()},
        )
        return (dst_dir, True)
    finally:
        _release_file_lock(lock_h)


def cleanup_local_cache_if_unused(cache_root: Path, dataset_name: str) -> bool:
    """Delete cached dataset ONLY if we can acquire a non-blocking exclusive lock (no active readers)."""
    dst_dir = cache_root.expanduser() / dataset_name
    if not dst_dir.is_dir():
        return False
    lock_file = cache_root.expanduser() / f".{sanitize_token(dataset_name)}.lock"
    handle = lock_file.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        except ImportError:
            pass
        shutil.rmtree(dst_dir, ignore_errors=True)
        return True
    finally:
        _release_file_lock(handle)


# ---------------------------------------------------------------------------
# Smart Auto-Resume checkpoint selector
# ---------------------------------------------------------------------------


def _read_checkpoint_step(path: Path) -> int | None:
    """Validate that a trusted local Lightning checkpoint is readable and return its global_step."""
    if not path.is_file() or path.stat().st_size < 128:
        return None
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(payload, dict) or "state_dict" not in payload:
        return None
    step = payload.get("global_step")
    return int(step) if isinstance(step, (int, float)) else 0


def resolve_resume_checkpoint(resume_arg: str | None, run_dir: Path) -> Path | None:
    """Select the freshest readable checkpoint when `--resume auto` or validate an explicit path."""
    if not resume_arg:
        return None
    if resume_arg.strip().lower() != "auto":
        explicit = Path(resume_arg).expanduser()
        if _read_checkpoint_step(explicit) is None:
            raise RuntimeError(f"Checkpoint explícito ilegible o corrupto: {explicit}")
        return explicit

    candidates: list[Path] = []
    for rel in [
        "checkpoints/last.ckpt",
        "recovery/last.ckpt",
        "checkpoints/best.ckpt",
    ]:
        p = run_dir / rel
        if p.is_file():
            candidates.append(p)
    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.glob("*.ckpt")):
            if p not in candidates:
                candidates.append(p)

    best_path: Path | None = None
    best_step = -1
    for cand in candidates:
        step = _read_checkpoint_step(cand)
        if step is not None and step > best_step:
            best_step = step
            best_path = cand
    if candidates and best_path is None:
        # Returning None here would silently start from scratch on top of a damaged run.
        raise RuntimeError(
            f"--resume auto: hay {len(candidates)} checkpoint(s) en {run_dir} pero ninguno es legible. "
            "Recupera una copia, o usa --overwrite (sin --resume) para archivarlos y empezar de cero."
        )
    return best_path


def load_weights_from_checkpoint(model: Any, ckpt_path: Path) -> Path:
    """Load ONLY model weights (state_dict, strict=True) for fine-tuning with fresh optimizer/epoch=0."""
    resolved = ckpt_path.expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"No existe el checkpoint para --init-from-checkpoint: {resolved}")
    import torch

    payload = torch.load(resolved, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise RuntimeError(f"Checkpoint inválido (sin state_dict) en --init-from-checkpoint: {resolved}")
    model.load_state_dict(payload["state_dict"], strict=True)
    return resolved


# ---------------------------------------------------------------------------
# Hub failover sync & decoupled periodic backup
# ---------------------------------------------------------------------------


def parse_hub_spec(spec: str | None) -> tuple[str, str] | None:
    if not spec or ":" not in spec:
        return None
    host, path = spec.split(":", 1)
    host = host.strip().lower()
    path = path.strip()
    return (host, path) if (host and path) else None


def _inter_node_ssh_cmd() -> str:
    key = Path.home() / ".ssh" / "id_ed25519_paper_sync"
    parts = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if key.is_file():
        parts.extend(["-i", str(key)])
    return " ".join(shlex.quote(p) for p in parts)


def _rsync_to_hub_endpoint(
    src_dir: Path,
    *,
    run_id: str,
    hub_host: str,
    hub_path: str,
    local_hostname: str,
    subpath: str = "",
    exclude_last: bool = True,
    timeout_sec: int = 120,
) -> tuple[bool, str]:
    """Push `src_dir` to `hub_host:hub_path/run_id[/subpath]` over direct DCC LAN or local copy."""
    rel = f"{run_id}/{subpath}".rstrip("/")
    dst_raw = f"{hub_path.rstrip('/')}/{rel}/"
    excludes = ["--exclude=checkpoints/last.ckpt"] if exclude_last else []

    if hub_host == local_hostname:
        dst_local = Path(dst_raw).expanduser()
        dst_local.mkdir(parents=True, exist_ok=True)
        if shutil.which("rsync"):
            cmd = ["rsync", "-az", "--delay-updates", *excludes, f"{str(src_dir).rstrip('/')}/", f"{str(dst_local)}/"]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            return (res.returncode == 0, (res.stderr or res.stdout).strip())
        # Fallback pure Python copy (Windows tests / no rsync)
        for item in src_dir.rglob("*"):
            rel_item = item.relative_to(src_dir)
            if exclude_last and rel_item.as_posix() == "checkpoints/last.ckpt":
                continue
            target = dst_local / rel_item
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
        return (True, "copied locally")

    if not shutil.which("rsync"):
        return (False, "rsync no instalado")

    lan_host = f"{hub_host}.dcc.uchile.cl"
    ssh_cmd = _inter_node_ssh_cmd()
    user = os.environ.get("USER") or "vimunoz"
    mkdir_remote = f'mkdir -p "$HOME"/{shlex.quote(dst_raw[2:])}' if dst_raw.startswith("~/") else f"mkdir -p {shlex.quote(dst_raw)}"
    mk = subprocess.run(
        [*shlex.split(ssh_cmd), f"{user}@{lan_host}", mkdir_remote],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if mk.returncode != 0:
        return (False, f"mkdir {hub_host}: {(mk.stderr or mk.stdout).strip()[:160]}")

    cmd = [
        "rsync",
        "-az",
        "--delay-updates",
        *excludes,
        "-e",
        ssh_cmd,
        f"{str(src_dir).rstrip('/')}/",
        f"{user}@{lan_host}:{dst_raw}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    return (res.returncode == 0, (res.stderr or res.stdout).strip()[:160])


def sync_run_with_failover(
    run_dir: Path,
    *,
    run_id: str,
    hub_endpoints: list[tuple[str, str]],
    local_hostname: str,
) -> tuple[bool, str | None, list[str]]:
    """Try hubs in order (primary -> secondary). Returns (ok, chosen_hub, errors)."""
    errors: list[str] = []
    for hub_host, hub_path in hub_endpoints:
        try:
            ok, msg = _rsync_to_hub_endpoint(
                run_dir,
                run_id=run_id,
                hub_host=hub_host,
                hub_path=hub_path,
                local_hostname=local_hostname,
                exclude_last=True,
                timeout_sec=180,
            )
        except Exception as err:
            ok, msg = False, str(err)
        if ok:
            # Clean any old recovery/last.ckpt on the synced hub
            _cleanup_hub_recovery(run_id, hub_host, hub_path, local_hostname)
            return (True, f"{hub_host}:{hub_path}", errors)
        errors.append(f"{hub_host}: {msg}")
    return (False, None, errors)


def _cleanup_hub_recovery(run_id: str, hub_host: str, hub_path: str, local_hostname: str) -> None:
    rel_rec = f"{hub_path.rstrip('/')}/{run_id}/recovery"
    try:
        if hub_host == local_hostname:
            shutil.rmtree(Path(rel_rec).expanduser(), ignore_errors=True)
        else:
            lan_host = f"{hub_host}.dcc.uchile.cl"
            user = os.environ.get("USER") or "vimunoz"
            rm_cmd = f'rm -rf "$HOME"/{shlex.quote(rel_rec[2:])}' if rel_rec.startswith("~/") else f"rm -rf {shlex.quote(rel_rec)}"
            subprocess.run([*shlex.split(_inter_node_ssh_cmd()), f"{user}@{lan_host}", rm_cmd], timeout=15, capture_output=True)
    except Exception:
        pass


def spawn_nonblocking_recovery_backup(
    run_dir: Path,
    *,
    run_id: str,
    hub_endpoints: list[tuple[str, str]],
    local_hostname: str,
) -> subprocess.Popen | None:
    """Snapshot `last.ckpt` via instant hardlink and push to hub in a detached background subprocess."""
    last_ckpt = run_dir / "checkpoints" / "last.ckpt"
    if not last_ckpt.is_file() or not hub_endpoints:
        return None
    snap_dir = run_dir / ".recovery_staging"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_ckpt = snap_dir / "last.ckpt"
    try:
        if snap_ckpt.exists():
            snap_ckpt.unlink()
        try:
            os.link(last_ckpt, snap_ckpt)
        except OSError:
            shutil.copy2(last_ckpt, snap_ckpt)
        for meta_name in ("config_resolved.yaml", "run_meta.json", "metrics.csv", "status.json"):
            src = run_dir / meta_name
            if src.is_file():
                shutil.copy2(src, snap_dir / meta_name)
    except OSError:
        return None

    # Spawn a detached Python helper so training never waits on network I/O
    helper_code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from scripts.run_experiment import _rsync_to_hub_endpoint; "
        f"eps = {hub_endpoints!r}; "
        f"src = Path({str(snap_dir)!r}); "
        f"rid = {run_id!r}; lh = {local_hostname!r}\n"
        "for h, p in eps:\n"
        "  try:\n"
        "    ok, _ = _rsync_to_hub_endpoint(src, run_id=rid, hub_host=h, hub_path=p, local_hostname=lh, subpath='recovery', exclude_last=False, timeout_sec=120)\n"
        "    if ok: break\n"
        "  except Exception: pass\n"
    )
    return subprocess.Popen(
        [sys.executable, "-c", helper_code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


# ---------------------------------------------------------------------------
# Dynamic instantiation from YAML config
# ---------------------------------------------------------------------------


_SCI_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+$")


def _coerce_yaml_sci_float(value: Any) -> Any:
    """Cast PyYAML 1.1 scientific-notation strings (e.g. '1e-4') to float safely."""
    if isinstance(value, str):
        stripped = value.strip()
        if _SCI_FLOAT_RE.match(stripped):
            try:
                num = float(stripped)
                if math.isfinite(num):
                    return num
            except ValueError:
                pass
    return value


def _instantiate_from_spec(spec: Any) -> Any:
    if isinstance(spec, dict):
        if "class_path" in spec:
            module_path, _, cls_name = str(spec["class_path"]).rpartition(".")
            mod = importlib.import_module(module_path)
            cls = getattr(mod, cls_name)
            init_args = {k: _instantiate_from_spec(v) for k, v in (spec.get("init_args") or {}).items()}
            return cls(**init_args)
        return {k: _instantiate_from_spec(v) for k, v in spec.items()}
    if isinstance(spec, list):
        return [_instantiate_from_spec(item) for item in spec]
    return _coerce_yaml_sci_float(spec)


_QUOTED_BOOLEANS = {"true", "false", "yes", "no", "on", "off"}


def reject_quoted_booleans(node: Any, path: str = "") -> None:
    """Fail on `key: "false"`: a non-empty string is truthy, so it would switch the option ON."""
    if isinstance(node, dict):
        for key, value in node.items():
            reject_quoted_booleans(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            reject_quoted_booleans(value, f"{path}[{i}]")
    elif isinstance(node, str) and node.strip().lower() in _QUOTED_BOOLEANS:
        raise ValueError(f"{path}: el texto {node!r} no es un booleano. Escríbelo sin comillas en el YAML.")


def resolve_training_config(
    raw_cfg: dict[str, Any],
    *,
    seed: int,
    dataset_path: Path,
    precision: str | None = None,
    batch_size: int | None = None,
    accumulate_grad_batches: int | None = None,
    max_epochs: int | None = None,
    accelerator: str | None = None,
    data_seed: int | None = None,
) -> dict[str, Any]:
    reject_quoted_booleans(raw_cfg)
    cfg = json.loads(json.dumps(raw_cfg))  # deep copy plain YAML structures
    cfg["seed_everything"] = int(seed)
    if data_seed is not None:
        cfg["data_seed"] = int(data_seed)
    cfg.setdefault("trainer", {})
    cfg.setdefault("model", {})
    cfg.setdefault("data", {})

    cfg["data"]["dataset_path"] = str(dataset_path)
    if batch_size is not None:
        cfg["data"]["batch_size"] = int(batch_size)
    if precision is not None:
        cfg["trainer"]["precision"] = str(precision)
    if accumulate_grad_batches is not None:
        cfg["trainer"]["accumulate_grad_batches"] = int(accumulate_grad_batches)
    if max_epochs is not None:
        cfg["trainer"]["max_epochs"] = int(max_epochs)
    if accelerator is not None:
        cfg["trainer"]["accelerator"] = str(accelerator)
        if accelerator == "cpu":
            cfg["trainer"]["devices"] = 1
    else:
        # When running on GPU with CUDA_VISIBLE_DEVICES masked to 1 GPU, device index is [0]
        cfg["trainer"]["devices"] = [0]
    return cfg


def collect_env_versions() -> dict[str, Any]:
    """Library/driver versions that affect numerics, recorded in run_meta.json."""
    import platform

    env: dict[str, Any] = {"python": platform.python_version()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    except Exception:
        pass
    for mod in ("lightning", "numpy"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    return env


def append_metrics_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    fieldnames = METRICS_CSV_FIELDS
    if not need_header:
        # Resumed runs keep the header they were started with (older runs: 7 columns).
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            existing = next(csv.reader(handle), None)
        if existing:
            fieldnames = existing
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if need_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def build_checkpoint_callback(ckpt_dir: Path) -> Any:
    """ModelCheckpoint (best.ckpt + last.ckpt) that survives resuming in a different folder.

    Lightning drops the best score when `dirpath` changed since the checkpoint was written, so the
    first epoch after moving a run to another node replaced `best.ckpt` even if it was worse.
    """
    import torch
    from lightning.pytorch.callbacks import ModelCheckpoint

    class RelocatableModelCheckpoint(ModelCheckpoint):
        @property
        def state_key(self) -> str:
            # The key includes the class name: keep the original so existing checkpoints match.
            return super().state_key.replace(type(self).__qualname__, "ModelCheckpoint", 1)

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            if state_dict.get("dirpath", self.dirpath) != self.dirpath:
                state_dict = self._relocated(state_dict)
            super().load_state_dict(state_dict)

        def _relocated(self, state: dict[str, Any]) -> dict[str, Any]:
            new_best = Path(self.dirpath) / "best.ckpt"
            score = state.get("best_model_score")
            if new_best.is_file():
                # The file in this folder may be an older copy than the one `state` remembers.
                own = torch.load(new_best, map_location="cpu", weights_only=False).get("callbacks", {})
                score = own.get(self.state_key, {}).get("best_model_score", score)
            else:
                old_best = Path(state.get("best_model_path") or "")
                if not old_best.is_file():
                    return state  # nothing to protect: Lightning warns and starts a new best
                new_best.parent.mkdir(parents=True, exist_ok=True)
                tmp = new_best.with_name(".best.ckpt.tmp")
                shutil.copy2(old_best, tmp)
                os.replace(tmp, new_best)
            if score is None:
                return state
            best = str(new_best)
            return {
                **state,
                "dirpath": self.dirpath,
                "best_model_score": score,
                "best_model_path": best,
                "kth_best_model_path": best,
                "kth_value": score,
                "best_k_models": {best: score},
                "last_model_path": str(Path(self.dirpath) / "last.ckpt"),
            }

    return RelocatableModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        enable_version_counter=False,
    )


def build_monitor_callback(
    *,
    run_dir: Path,
    status: RunStatus,
    hub_endpoints: list[tuple[str, str]],
    heartbeat_interval_sec: float = 60.0,
    backup_interval_sec: float = 3600.0,
    backup_min_elapsed_sec: float = 1800.0,
):
    """Create the Lightning Callback that writes status.json, metrics.csv, and triggers backups."""
    import lightning
    import torch

    class PaperMonitorCallback(lightning.Callback):
        def __init__(self) -> None:
            self._train_start_mono = time.monotonic()
            self._epoch_start_mono = time.monotonic()
            self._epoch_steps = 0
            self._last_heartbeat_mono = 0.0
            self._last_backup_mono = time.monotonic()
            self._last_ckpt_mtime: float = 0.0
            self._backup_proc: subprocess.Popen | None = None
            self._epoch_durations: list[float] = []
            self._last_train_loss: float | None = None
            self._pending_row: dict[str, Any] | None = None

        def _flush_status(self, trainer: lightning.Trainer) -> None:
            status.epoch = int(trainer.current_epoch)
            status.max_epochs = int(trainer.max_epochs or 0)
            status.global_step = int(trainer.global_step)
            if torch.cuda.is_available():
                try:
                    status.peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024.0**3), 3)
                except Exception:
                    pass
            status.updated_utc = utc_now_iso()
            atomic_write_json(run_dir / "status.json", status.to_dict())
            self._last_heartbeat_mono = time.monotonic()

        def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            status.state = "running"
            self._train_start_mono = time.monotonic()
            self._flush_status(trainer)

        def on_train_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            self._epoch_start_mono = time.monotonic()
            self._epoch_steps = 0

        def on_train_batch_end(
            self,
            trainer: lightning.Trainer,
            pl_module: lightning.LightningModule,
            outputs: Any,
            batch: Any,
            batch_idx: int,
        ) -> None:
            self._epoch_steps += 1
            loss_val = None
            if isinstance(outputs, dict) and "loss" in outputs:
                loss_val = float(outputs["loss"].detach().item())
            elif isinstance(outputs, torch.Tensor):
                loss_val = float(outputs.detach().item())
            if loss_val is not None:
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite train_loss detected ({loss_val}) at step {trainer.global_step}")
                self._last_train_loss = loss_val

            now = time.monotonic()
            if (now - self._last_heartbeat_mono) >= heartbeat_interval_sec:
                elapsed_ep = max(1e-3, now - self._epoch_start_mono)
                status.it_per_sec = round(self._epoch_steps / elapsed_ep, 3)
                status.train_loss = round(self._last_train_loss, 6) if self._last_train_loss is not None else status.train_loss
                self._flush_status(trainer)

        def on_validation_epoch_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            if trainer.sanity_checking:
                return
            metrics = trainer.callback_metrics
            epoch_sec = max(1e-3, time.monotonic() - self._epoch_start_mono)
            self._epoch_durations.append(epoch_sec)
            if len(self._epoch_durations) > 5:
                self._epoch_durations.pop(0)

            train_loss = metrics.get("train_loss")
            val_loss = metrics.get("val_loss")
            t_val = float(train_loss.detach().item()) if isinstance(train_loss, torch.Tensor) else self._last_train_loss
            v_val = float(val_loss.detach().item()) if isinstance(val_loss, torch.Tensor) else None

            if v_val is not None and not math.isfinite(v_val):
                raise RuntimeError(f"Non-finite val_loss detected ({v_val}) at epoch {trainer.current_epoch}")

            lr_val: float | None = None
            if trainer.optimizers:
                lr_val = float(trainer.optimizers[0].param_groups[0].get("lr", 0.0))

            status.train_loss = round(t_val, 6) if t_val is not None else None
            status.val_loss = round(v_val, 6) if v_val is not None else None
            status.lr = lr_val
            status.epoch_sec = round(epoch_sec, 2)
            status.it_per_sec = round(self._epoch_steps / epoch_sec, 3) if self._epoch_steps > 0 else status.it_per_sec
            if v_val is not None and (status.best_val_loss is None or v_val < status.best_val_loss):
                status.best_val_loss = round(v_val, 6)
                status.best_epoch = int(trainer.current_epoch)

            rem_epochs = max(0, int(trainer.max_epochs or 0) - int(trainer.current_epoch) - 1)
            avg_ep = sum(self._epoch_durations) / len(self._epoch_durations)
            status.eta_sec = round(rem_epochs * avg_ep, 1)

            self._flush_status(trainer)
            # The row is written in on_train_epoch_end: Lightning runs validation *before* it
            # aggregates the training epoch, so epoch-mean train metrics are not ready here.
            self._pending_row = {
                "epoch": int(trainer.current_epoch),
                "val_loss": status.val_loss if status.val_loss is not None else "",
                "lr": f"{lr_val:.8g}" if lr_val is not None else "",
                "epoch_sec": status.epoch_sec,
                "it_per_sec": status.it_per_sec if status.it_per_sec is not None else "",
                "peak_vram_gb": status.peak_vram_gb if status.peak_vram_gb is not None else "",
            }
            self._maybe_trigger_backup()

        def on_train_epoch_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            row = self._pending_row or {"epoch": int(trainer.current_epoch)}
            self._pending_row = None
            metrics = trainer.callback_metrics
            train_loss = metrics.get("train_loss")
            if isinstance(train_loss, torch.Tensor) and math.isfinite(float(train_loss)):
                status.train_loss = round(float(train_loss.detach().item()), 6)
                self._flush_status(trainer)
            for key in EXTRA_METRIC_KEYS:
                value = metrics.get(key)
                if isinstance(value, torch.Tensor):
                    value = float(value.detach().item())
                if isinstance(value, (int, float)) and math.isfinite(value):
                    row[key] = f"{value:.6g}"
            row["train_loss"] = status.train_loss if status.train_loss is not None else ""
            append_metrics_row(run_dir / "metrics.csv", row)

        def _maybe_trigger_backup(self) -> None:
            if not hub_endpoints or backup_interval_sec <= 0:
                return
            now = time.monotonic()
            if (now - self._train_start_mono) < backup_min_elapsed_sec:
                return
            if (now - self._last_backup_mono) < backup_interval_sec:
                return
            if self._backup_proc is not None and self._backup_proc.poll() is None:
                return  # previous backup still running
            last_ckpt = run_dir / "checkpoints" / "last.ckpt"
            if not last_ckpt.is_file():
                return
            mtime = last_ckpt.stat().st_mtime
            if mtime <= self._last_ckpt_mtime:
                return
            self._backup_proc = spawn_nonblocking_recovery_backup(
                run_dir,
                run_id=status.run_id,
                hub_endpoints=hub_endpoints,
                local_hostname=status.hostname,
            )
            self._last_backup_mono = now
            self._last_ckpt_mtime = mtime

    return PaperMonitorCallback()


# ---------------------------------------------------------------------------
# Auto-evaluation via Carril 2's unified evaluator
# ---------------------------------------------------------------------------


# The only files a dataset *folder* may resolve to. Anything else is an error: picking "the first
# .h5" silently evaluated on train.h5 when test.h5 was missing (audit M-10).
EVAL_H5_NAMES = ("test.h5", "shapenet.h5", "scanobject.h5", "scanobject_bg.h5")
VALID_SUFFIX = ":valid"


def _resolve_eval_h5(dataset_spec: str, *, cache_root: Path, data_root: Path) -> tuple[str, Path]:
    """Resolve one ``--eval-datasets`` item to ``(output folder name, .h5 path)``.

    Accepts a dataset name/folder (its test file), ``<dataset>:valid`` (its ``valid.h5``) or an
    explicit ``.h5`` file. The folder name carries the split unless it is the test one, so
    ``valid.h5`` can never overwrite the results of ``test.h5`` (audit A-4).
    """
    p = Path(dataset_spec).expanduser()
    if p.is_file():
        if p.stem.casefold() == "train":
            raise ValueError(f"Prohibido evaluar sobre el split de entrenamiento (train): {p}")
        parent = p.parent.name
        if not parent:
            return (p.stem, p)
        return (parent if p.stem == "test" else f"{parent}_{p.stem}", p)

    want_valid = dataset_spec.endswith(VALID_SUFFIX)
    name = dataset_spec[: -len(VALID_SUFFIX)] if want_valid else dataset_spec
    allowed = ("valid.h5",) if want_valid else EVAL_H5_NAMES
    local_dir, _ = prepare_local_dataset_cache(name, cache_root=cache_root, data_root=data_root)
    for fname in allowed:
        cand = local_dir / fname
        if cand.is_file():
            return (f"{local_dir.name}_valid" if want_valid else local_dir.name, cand)
    found = ", ".join(sorted(f.name for f in local_dir.glob("*.h5"))) or "ninguno"
    raise FileNotFoundError(
        f"{local_dir} no tiene archivo de evaluación ({' / '.join(allowed)}); archivos .h5: {found}. "
        "No se usa ningún otro split como reemplazo."
    )


def select_eval_checkpoint(best_model_path: str | None, ckpt_dir: Path) -> Path:
    """Checkpoint with the lowest ``val_loss``; raises instead of falling back to ``last.ckpt``."""
    candidates = ([Path(best_model_path)] if best_model_path else []) + [ckpt_dir / "best.ckpt"]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No existe best.ckpt (buscado en {', '.join(map(str, candidates))}). No se evalúa last.ckpt "
        "en su lugar; el entrenamiento queda intacto en la carpeta de checkpoints."
    )


def run_post_train_evaluations(
    *,
    checkpoint_path: Path,
    eval_datasets: list[str],
    run_dir: Path,
    run_id: str,
    cache_root: Path,
    data_root: Path,
    device: str = "auto",
    postprocess: str = "auto",
    cluster_rep: str = "mean",
    init_checkpoint_info: dict[str, Any] | None = None,
) -> list[Path]:
    import torch
    from src.metrics.evaluate import parse_args as eval_parse_args, run_evaluation

    # Guarantee strict FP32 evaluation (100% identical to T0-2, no TF32/AMP drift)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    summary_paths: list[Path] = []
    eval_csv = run_dir / "evaluations.csv"
    # Resolve everything first: a missing split or a folder collision must fail before any inference.
    resolved: dict[str, Path] = {}
    for ds_spec in eval_datasets:
        ds_name, h5_path = _resolve_eval_h5(ds_spec, cache_root=cache_root, data_root=data_root)
        if ds_name in resolved:
            raise ValueError(
                f"{resolved[ds_name]} y {h5_path} escribirían en la misma carpeta eval/{ds_name}; "
                "evalúalos por separado."
            )
        resolved[ds_name] = h5_path
    for ds_name, h5_path in resolved.items():
        out_dir = run_dir / "eval" / ds_name
        argv = [
            "--checkpoint",
            str(checkpoint_path),
            "--dataset",
            str(h5_path),
            "--output-dir",
            str(out_dir),
            "--run-name",
            run_id.replace("/", "_"),
            "--append-csv",
            str(eval_csv),
            # The run's own CSV follows eval/<dataset>/, which a re-run overwrites too
            "--csv-on-duplicate",
            "replace",
            "--device",
            device,
            "--amp",
            "none",
            "--postprocess",
            postprocess,
            "--cluster-rep",
            cluster_rep,
            # Shared RELELA nodes: never use `--workers auto` (saturated/dropped relela-03 on 2026-12-18); cap at 4.
            "--workers",
            "4",
            "--save-predictions",
            "--save-per-shape",
            "--quiet",
        ]
        if init_checkpoint_info:
            # Propagate fine-tuning provenance into eval/<ds>/summary.json and evaluations.csv
            argv += ["--init-checkpoint-json", json.dumps({k: init_checkpoint_info.get(k) for k in INIT_CHECKPOINT_FIELDS})]
        eval_args = eval_parse_args(argv)
        run_evaluation(eval_args)
        summary_paths.append(out_dir / "summary.json")
    return summary_paths


# ---------------------------------------------------------------------------
# Main CLI & orchestration
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RELELA reproducible experiment runner")
    p.add_argument("--exp-id", required=True, help="Experiment identifier, e.g. E20_pct_mha14_rsd03")
    p.add_argument("--seed", type=int, required=True, help="Random seed (e.g. 13, 17, 29)")
    p.add_argument("--config", type=Path, required=True, help="Base YAML config in configs/paper/")
    p.add_argument("--gpu", type=int, default=0, help="Physical GPU index (use -1 for CPU)")
    p.add_argument("--dataset", required=True, help="Dataset name (in /data/vimunoz) or local directory path")
    p.add_argument("--run-dir", type=Path, required=True, help="Run output directory")
    p.add_argument("--cache-dir", type=Path, default=Path.home() / "paper_cache", help="Local HDF5 cache root")
    p.add_argument("--data-root", type=Path, default=Path("/data/vimunoz"), help="Read-only dataset source root")
    p.add_argument(
        "--eval-datasets",
        default="",
        help="Comma-separated datasets to evaluate post-train (their test split; '<dataset>:valid' for valid.h5)",
    )
    p.add_argument(
        "--eval-postprocess",
        default="auto",
        help="Postprocess mode for automatic post-train evaluation (default: auto -> dbscan for dense, none for global/query)",
    )
    p.add_argument(
        "--eval-cluster-rep",
        default="mean",
        help="Cluster representative for post-train evaluation (default: mean per paper main table)",
    )
    p.add_argument("--resume", default=None, help="'auto' or explicit checkpoint path")
    p.add_argument(
        "--rerun-finished",
        action="store_true",
        help="With --resume auto, train again even if status.json says finished (default: skip, exit 0)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Start from scratch in a run dir that already has checkpoints; the old run is moved to _prev_<utc>/",
    )
    p.add_argument(
        "--init-from-checkpoint",
        default=None,
        help="Load model weights only (state_dict, strict=True) for fine-tuning; ignored if --resume finds a run checkpoint",
    )
    p.add_argument(
        "--init-source-run",
        default=None,
        help="Label of the run that produced --init-from-checkpoint (default: derived from its run_meta.json/path)",
    )
    p.add_argument(
        "--init-source-protocol",
        default=None,
        help="Free-text training protocol of the init checkpoint (default: derived from its hyper-parameters)",
    )
    p.add_argument("--hub-primary", default="relela-03:~/paper_runs", help="Primary hub host:path")
    p.add_argument("--hub-secondary", default="relela-06:~/paper_runs_mirror", help="Secondary hub host:path")
    p.add_argument("--launched-by", default="manual", choices=["bot", "manual", "agent"])
    p.add_argument("--cleanup-cache", action="store_true", help="Remove local dataset cache post-run if unused")
    p.add_argument("--min-free-gb", type=float, default=20.0, help="Minimum free disk GB for pre-flight")
    p.add_argument("--backup-interval-min", type=float, default=60.0, help="Periodic last.ckpt backup interval (0=off)")
    p.add_argument("--precision", default=None, help="Override trainer.precision (e.g. bf16-mixed, 32-true)")
    p.add_argument("--batch-size", type=int, default=None, help="Override data.batch_size")
    p.add_argument("--accumulate-grad-batches", type=int, default=None, help="Override trainer.accumulate_grad_batches")
    p.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override trainer.max_epochs. When extending a run the LR stays at its floor past the original schedule",
    )
    p.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help="Re-seed RNGs after model init (decouples weight init = --seed from data order/rotations)",
    )
    p.add_argument("--accelerator", default=None, choices=["gpu", "cpu"], help="Override trainer.accelerator")
    p.add_argument("--skip-preflight", action="store_true", help="Skip live nvidia-smi pre-flight (hard blacklist still enforced)")
    p.add_argument("--skip-eval", action="store_true", help="Skip post-train unified evaluation")
    p.add_argument("--skip-hub-sync", action="store_true", help="Skip pushing finished run to hubs")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check pre-flight, dataset, config and resume checkpoint; writes nothing and does not train",
    )
    return p


def foreign_run_dir_reason(run_dir: Path, run_id: str) -> str | None:
    """Refuse a run dir whose status.json belongs to another run (copy-paste error in a job script).

    Two different runs sharing one directory overwrite each other's checkpoints, metrics and
    status, and `--resume auto` would silently continue the other run's checkpoint.
    """
    try:
        prev = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    prev_id = prev.get("run_id") if isinstance(prev, dict) else None
    if prev_id and prev_id != run_id:
        return (
            f"el run-dir {run_dir} pertenece a `{prev_id}` (según su status.json), no a `{run_id}`. "
            "Revisa --run-dir / --exp-id / --seed."
        )
    return None


def acquire_run_dir_lock(run_dir: Path) -> Any:
    """Non-blocking exclusive lock on run_dir/.run.lock, held for the process lifetime.

    Returns the open handle (keep a reference), None where locking is unavailable (Windows,
    filesystems without flock), or False if another live process already holds it.
    """
    handle = (run_dir / ".run.lock").open("a+", encoding="utf-8")
    try:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        handle.close()
        return None
    except BlockingIOError:
        handle.close()
        return False
    except OSError:
        handle.close()
        return None
    return handle


def finished_run_skip_reason(run_dir: Path, args: argparse.Namespace) -> str | None:
    """Why a `--resume auto` launch must not touch an already finished run, or None to proceed.

    Without this, re-launching a finished run (a chained SLURM job, a bot /resume) restores its
    checkpoint and trains again: an early-stopped run trains extra epochs and overwrites
    `last.ckpt`. Extending a run on purpose stays possible with a larger `--max-epochs`, and
    `--rerun-finished` forces the old behaviour.
    """
    if getattr(args, "rerun_finished", False):
        return None
    if (args.resume or "").strip().lower() != "auto":
        return None
    try:
        prev = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(prev, dict) or prev.get("state") != "finished":
        return None
    prev_max = prev.get("max_epochs")
    if args.max_epochs is not None and isinstance(prev_max, int) and args.max_epochs > prev_max:
        return None
    return (
        f"status.json ya dice finished (ep {prev.get('epoch')}/{prev_max}); no se reentrena. "
        "Usa --max-epochs mayor para extenderla o --rerun-finished para forzar."
    )


def existing_checkpoints_reason(run_dir: Path, args: argparse.Namespace) -> str | None:
    """Why this launch would destroy the checkpoints already in run_dir, or None to proceed.

    A launch without `--resume` trains from scratch and its first epoch replaces `best.ckpt`.
    """
    if args.overwrite and args.resume:
        return "--overwrite empieza de cero y --resume continúa: usa solo uno."
    found = sorted((run_dir / "checkpoints").glob("*.ckpt")) + sorted((run_dir / "recovery").glob("*.ckpt"))
    if not found or args.overwrite:
        return None
    resume = (args.resume or "").strip()
    if resume.lower() == "auto":
        return None
    if resume and run_dir.resolve() in Path(resume).expanduser().resolve().parents:
        return None
    names = ", ".join(p.relative_to(run_dir).as_posix() for p in found[:4])
    how = "el checkpoint de --resume está fuera de esta carpeta" if resume else "no se pasó --resume"
    return (
        f"{run_dir} ya tiene checkpoints ({names}) y {how}: se perdería best.ckpt. "
        "Usa --resume auto para continuar, u --overwrite para archivar lo anterior y empezar de cero."
    )


def archive_previous_run(run_dir: Path) -> Path | None:
    """Move everything in run_dir to run_dir/_prev_<utc>/ (for --overwrite). Nothing is deleted."""
    old = [p for p in run_dir.iterdir() if p.name != ".run.lock" and not p.name.startswith("_prev_")]
    if not old:
        return None
    dest = run_dir / f"_prev_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    dest.mkdir()
    for item in old:
        item.rename(dest / item.name)
    return dest


def dry_run_experiment(args: argparse.Namespace, run_dir: Path, run_id: str) -> int:
    """Everything a launch would check, without writing a single file.

    A dry run used to leave `state=finished` in status.json, and the real launch with
    `--resume auto` then skipped the run as already done.
    """
    try:
        reason = foreign_run_dir_reason(run_dir, run_id) or existing_checkpoints_reason(run_dir, args)
        if reason is not None:
            raise RuntimeError(reason)
        run_preflight(
            hostname=short_hostname(),
            gpu_index=args.gpu,
            run_dir=run_dir,
            config_path=args.config.expanduser(),
            min_free_gb=args.min_free_gb,
            skip_gpu_check=args.skip_preflight or args.accelerator == "cpu" or args.gpu < 0,
        )
        dataset_dir = locate_dataset(args.dataset, cache_root=args.cache_dir, data_root=args.data_root)
        resolve_training_config(
            yaml.safe_load(args.config.expanduser().read_text(encoding="utf-8")) or {},
            seed=args.seed,
            dataset_path=dataset_dir,
            precision=args.precision,
            batch_size=args.batch_size,
            accumulate_grad_batches=args.accumulate_grad_batches,
            max_epochs=args.max_epochs,
            accelerator=args.accelerator,
            data_seed=args.data_seed,
        )
        resume_ckpt = resolve_resume_checkpoint(args.resume, run_dir)
        if args.init_from_checkpoint and resume_ckpt is None:
            init = Path(args.init_from_checkpoint).expanduser()
            if _read_checkpoint_step(init) is None:
                raise RuntimeError(f"Checkpoint inválido o ilegible para --init-from-checkpoint: {init}")
    except Exception as exc:
        print(f"[DRY-RUN ERROR] {run_id}: {exc}", file=sys.stderr)
        return 1
    skip_reason = finished_run_skip_reason(run_dir, args)
    if skip_reason is not None:
        print(f"[DRY-RUN] {run_id}: el lanzamiento real se saltaría: {skip_reason}")
        return 0
    print(f"[DRY-RUN OK] run_id={run_id} dataset={dataset_dir} resume={resume_ckpt}")
    return 0


def run_experiment(args: argparse.Namespace) -> int:
    hostname = short_hostname()
    run_id = make_run_id(args.exp_id, args.seed)
    run_dir = args.run_dir.expanduser()
    gpu_conflict = None if args.accelerator == "cpu" else pin_visible_gpu(args.gpu)
    if gpu_conflict is not None:
        print(f"[ERROR] {run_id}: {gpu_conflict}", file=sys.stderr)
        return 2
    if args.dry_run:
        return dry_run_experiment(args, run_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    foreign = foreign_run_dir_reason(run_dir, run_id)
    if foreign is not None:
        print(f"[ERROR] {run_id}: {foreign}", file=sys.stderr)
        return 2
    run_dir_lock = acquire_run_dir_lock(run_dir)
    if run_dir_lock is False:
        print(
            f"[ERROR] {run_id}: otro proceso ya usa {run_dir} (lock .run.lock tomado); no se lanza un segundo.",
            file=sys.stderr,
        )
        return 2
    skip_reason = finished_run_skip_reason(run_dir, args)
    if skip_reason is not None:
        print(f"[SKIP] {run_id}: {skip_reason}")
        return 0
    refusal = existing_checkpoints_reason(run_dir, args)
    if refusal is not None:
        print(f"[ERROR] {run_id}: {refusal}", file=sys.stderr)
        return 2
    if args.overwrite:
        archived = archive_previous_run(run_dir)
        if archived is not None:
            print(f"[OVERWRITE] {run_id}: corrida anterior archivada en {archived}")
    tmux_session = _detect_tmux_session(args.exp_id, args.seed)
    git_commit, git_dirty = get_git_info()
    if git_dirty:
        save_git_diff(run_dir / "git_diff.patch")

    hub_endpoints: list[tuple[str, str]] = []
    if not args.skip_hub_sync:
        for spec in (args.hub_primary, args.hub_secondary):
            parsed = parse_hub_spec(spec)
            if parsed is not None:
                hub_endpoints.append(parsed)

    status = RunStatus(
        exp_id=args.exp_id,
        seed=args.seed,
        hostname=hostname,
        gpu_index=args.gpu,
        state="starting",
        run_id=run_id,
        tmux_session=tmux_session,
        pid=os.getpid(),
    )
    atomic_write_json(run_dir / "status.json", status.to_dict())

    start_mono = time.monotonic()
    meta = RunMeta(
        exp_id=args.exp_id,
        seed=args.seed,
        hostname=hostname,
        gpu_index=args.gpu,
        run_id=run_id,
        git_commit=git_commit,
        git_dirty=git_dirty,
        dataset_name=dataset_cache_key(args.dataset),
        launched_by=args.launched_by,
    )

    cache_read_lock = None
    used_cache = False
    cached_dataset_name = dataset_cache_key(args.dataset)
    init_checkpoint_info: dict[str, Any] | None = None

    # Convert SIGTERM into KeyboardInterrupt so Lightning exits cleanly
    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt("SIGTERM received")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        # 1. Pre-flight safety checks
        skip_gpu = args.skip_preflight or args.accelerator == "cpu" or args.gpu < 0
        gpu_name = run_preflight(
            hostname=hostname,
            gpu_index=args.gpu,
            run_dir=run_dir,
            config_path=args.config.expanduser(),
            min_free_gb=args.min_free_gb,
            skip_gpu_check=skip_gpu,
        )
        if gpu_name == "cpu" and args.accelerator != "cpu" and args.gpu >= 0:
            # Pre-flight skipped (Colab/containers without nvidia-smi): report the GPU that is
            # really used instead of a misleading "cpu".
            gpu_name = detect_gpu_name(0) or gpu_name
        meta.gpu_name = gpu_name

        # 2. Local HDF5 dataset cache
        status.state = "caching_data"
        status.updated_utc = utc_now_iso()
        atomic_write_json(run_dir / "status.json", status.to_dict())

        local_dataset_dir, used_cache = prepare_local_dataset_cache(
            args.dataset,
            cache_root=args.cache_dir,
            data_root=args.data_root,
        )
        if used_cache:
            cached_dataset_name = dataset_cache_key(args.dataset)
        else:
            cached_dataset_name = local_dataset_dir.name
        # Always disambiguated (``ShapeNet_Symmetry_850-folds/fold_0``), also for local folders
        # that bypass the cache (the fine-tuning folds are passed as local paths).
        meta.dataset_name = dataset_cache_key(args.dataset)
        meta.dataset_fingerprint = dataset_fingerprint(local_dataset_dir)
        if used_cache:
            # Hold shared lock while reading cache so sibling runs don't delete it
            cache_read_lock = _acquire_file_lock(
                args.cache_dir.expanduser() / f".{sanitize_token(cached_dataset_name)}.lock",
                exclusive=False,
            )

        # 3. Resolve & freeze config_resolved.yaml
        raw_cfg = yaml.safe_load(args.config.expanduser().read_text(encoding="utf-8")) or {}
        resolved_cfg = resolve_training_config(
            raw_cfg,
            seed=args.seed,
            dataset_path=local_dataset_dir,
            precision=args.precision,
            batch_size=args.batch_size,
            accumulate_grad_batches=args.accumulate_grad_batches,
            max_epochs=args.max_epochs,
            accelerator=args.accelerator,
            data_seed=args.data_seed,
        )
        atomic_write_yaml(run_dir / "config_resolved.yaml", resolved_cfg)
        meta.precision = str((resolved_cfg.get("trainer") or {}).get("precision") or "32-true")

        # 4. Resolve resume checkpoint (if requested) or weights-only init checkpoint (for fine-tuning)
        resume_ckpt = resolve_resume_checkpoint(args.resume, run_dir)
        init_ckpt: Path | None = None
        if args.init_from_checkpoint and resume_ckpt is None:
            cand_init = Path(args.init_from_checkpoint).expanduser()
            if _read_checkpoint_step(cand_init) is None:
                raise RuntimeError(f"Checkpoint inválido o ilegible para --init-from-checkpoint: {cand_init}")
            init_ckpt = cand_init
        meta.resumed_from = str(resume_ckpt) if resume_ckpt is not None else None
        meta.init_from_checkpoint = str(init_ckpt) if init_ckpt is not None else None
        if init_ckpt is not None:
            init_checkpoint_info = inspect_init_checkpoint(
                init_ckpt,
                source_run=args.init_source_run,
                source_protocol=args.init_source_protocol,
            )
            for key, value in init_checkpoint_info.items():
                setattr(meta, key, value)
        atomic_write_json(run_dir / "run_meta.json", meta.to_dict())

        # 5. Build Lightning model, datamodule, callbacks & trainer
        import lightning
        import torch
        from src.dataset.SymDataModule import SymDataModule
        from src.model.LightningSymmetryModel import LightningSymmetryModel

        torch.set_float32_matmul_precision("high")
        lightning.seed_everything(int(resolved_cfg["seed_everything"]), workers=True)

        model_kwargs = _instantiate_from_spec(resolved_cfg.get("model") or {})
        data_kwargs = _instantiate_from_spec(resolved_cfg.get("data") or {})
        model = LightningSymmetryModel(**model_kwargs)
        if init_ckpt is not None and resume_ckpt is None:
            load_weights_from_checkpoint(model, init_ckpt)
        if resolved_cfg.get("data_seed") is not None:
            # Weights were drawn with seed_everything; data order, augmentation and GPU
            # rotations now follow data_seed instead.
            lightning.seed_everything(int(resolved_cfg["data_seed"]), workers=True)
        datamodule = SymDataModule(**data_kwargs)

        meta.num_params = sum(p.numel() for p in model.parameters())
        meta.env = collect_env_versions()
        atomic_write_json(run_dir / "run_meta.json", meta.to_dict())

        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_callback = build_checkpoint_callback(ckpt_dir)

        trainer_cfg = dict(resolved_cfg.get("trainer") or {})
        raw_callbacks = trainer_cfg.pop("callbacks", None) or []
        trainer_cfg.pop("logger", None)

        callbacks: list[Any] = [ckpt_callback]
        for cb_spec in raw_callbacks:
            if isinstance(cb_spec, dict):
                cp = str(cb_spec.get("class_path", ""))
                # ModelCheckpoint is standardized above; LearningRateMonitor requires a Lightning logger
                # (PaperMonitorCallback already logs lr per epoch to metrics.csv and status.json).
                if cp.endswith("ModelCheckpoint") or cp.endswith("LearningRateMonitor"):
                    continue
                callbacks.append(_instantiate_from_spec(cb_spec))

        monitor_cb = build_monitor_callback(
            run_dir=run_dir,
            status=status,
            hub_endpoints=hub_endpoints,
            backup_interval_sec=max(0.0, args.backup_interval_min * 60.0),
        )
        callbacks.append(monitor_cb)

        trainer = lightning.Trainer(
            default_root_dir=str(run_dir),
            logger=False,
            callbacks=callbacks,
            **trainer_cfg,
        )

        # 6. Fit
        trainer.fit(
            model=model,
            datamodule=datamodule,
            ckpt_path=str(resume_ckpt) if resume_ckpt is not None else None,
        )

        # 6b. Lightning (>=2.1) swallows KeyboardInterrupt inside `trainer.fit()` (graceful shutdown) and
        # returns normally without re-raising. Without this guard an interrupted run (/stop -> SIGINT/SIGTERM)
        # would be evaluated, marked "finished", synced to the hub and have its `last.ckpt` deleted.
        if getattr(trainer, "interrupted", False):
            raise KeyboardInterrupt("trainer.interrupted=True (SIGINT/SIGTERM durante fit); run incompleto")

        # 7. Automatic post-train unified evaluation
        if not args.skip_eval:
            best_ckpt = select_eval_checkpoint(ckpt_callback.best_model_path, ckpt_dir)
            status.state = "evaluating"
            status.updated_utc = utc_now_iso()
            atomic_write_json(run_dir / "status.json", status.to_dict())
            eval_list = [x.strip() for x in args.eval_datasets.split(",") if x.strip()] or [str(local_dataset_dir)]
            eval_device = "cpu" if (args.accelerator == "cpu" or args.gpu < 0) else "auto"
            run_post_train_evaluations(
                checkpoint_path=best_ckpt,
                eval_datasets=eval_list,
                run_dir=run_dir,
                run_id=run_id,
                cache_root=args.cache_dir,
                data_root=args.data_root,
                device=eval_device,
                postprocess=args.eval_postprocess,
                cluster_rep=args.eval_cluster_rep,
                init_checkpoint_info=init_checkpoint_info,
            )

        # 8. Mark finished before hub push so the synced hub copy reflects state="finished"
        meta.end_utc = utc_now_iso()
        meta.total_wall_sec = round(time.monotonic() - start_mono, 2)
        status.eta_sec = 0.0

        hub_ok = False
        hub_target: str | None = None
        if hub_endpoints:
            status.state = "syncing"
            status.updated_utc = utc_now_iso()
            atomic_write_json(run_dir / "status.json", status.to_dict())

            # Write finished status/meta right before pushing (or update after if failover fails)
            meta.hub_synced = True
            status.state = "finished"
            status.hub_synced = True
            status.updated_utc = utc_now_iso()
            atomic_write_json(run_dir / "run_meta.json", meta.to_dict())
            atomic_write_json(run_dir / "status.json", status.to_dict())

            hub_ok, hub_target, sync_errors = sync_run_with_failover(
                run_dir,
                run_id=run_id,
                hub_endpoints=hub_endpoints,
                local_hostname=hostname,
            )
            meta.hub_synced = hub_ok
            meta.hub_target = hub_target
            status.hub_synced = hub_ok
            if not hub_ok:
                atomic_write_text(run_dir / ".sync_pending", "\n".join(sync_errors) + "\n")
            else:
                (run_dir / ".sync_pending").unlink(missing_ok=True)
        else:
            hub_ok = True  # explicit --skip-hub-sync
            meta.hub_synced = True
            status.state = "finished"
            status.hub_synced = True

        # 9. Persist final metadata locally & safe cleanup of last.ckpt
        status.updated_utc = utc_now_iso()
        atomic_write_json(run_dir / "run_meta.json", meta.to_dict())
        atomic_write_json(run_dir / "status.json", status.to_dict())

        # Remove last.ckpt ONLY after fit + eval + confirmed hub sync (and best.ckpt exists)
        if hub_ok and (ckpt_dir / "best.ckpt").is_file():
            (ckpt_dir / "last.ckpt").unlink(missing_ok=True)
            shutil.rmtree(run_dir / ".recovery_staging", ignore_errors=True)

        return 0

    except KeyboardInterrupt as exc:
        status.state = "interrupted"
        status.last_error = str(exc) or "Interrumpido (SIGINT/SIGTERM)"
        status.updated_utc = utc_now_iso()
        atomic_write_json(run_dir / "status.json", status.to_dict())
        meta.end_utc = utc_now_iso()
        meta.total_wall_sec = round(time.monotonic() - start_mono, 2)
        atomic_write_json(run_dir / "run_meta.json", meta.to_dict())
        return 130

    except Exception as exc:
        tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-1200:]
        status.state = "failed"
        status.last_error = tb_tail
        status.updated_utc = utc_now_iso()
        atomic_write_json(run_dir / "status.json", status.to_dict())
        meta.end_utc = utc_now_iso()
        meta.total_wall_sec = round(time.monotonic() - start_mono, 2)
        atomic_write_json(run_dir / "run_meta.json", meta.to_dict())
        print(tb_tail, file=sys.stderr)
        return 1

    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        _release_file_lock(cache_read_lock)
        if args.cleanup_cache and used_cache and status.state == "finished":
            cleanup_local_cache_if_unused(args.cache_dir, cached_dataset_name)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
