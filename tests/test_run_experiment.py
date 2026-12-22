"""Unit & end-to-end smoke tests for scripts/run_experiment.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml
from lightning.pytorch.callbacks import Callback

from scripts.run_experiment import (
    _instantiate_from_spec,
    _resolve_eval_h5,
    build_parser,
    check_hard_blacklist,
    prepare_local_dataset_cache,
    resolve_resume_checkpoint,
    run_experiment,
    run_preflight,
    short_hostname,
    sync_run_with_failover,
)


def _create_tiny_h5_dataset(root: Path, n_train: int = 4, n_val: int = 2, n_test: int = 2) -> Path:
    """Create a tiny valid Symmetria-compatible HDF5 dataset (N=64 points) for fast CPU smoke tests."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    for split_name, count in [("train.h5", n_train), ("valid.h5", n_val), ("test.h5", n_test)]:
        with h5py.File(root / split_name, "w") as f:
            for i in range(count):
                # Create a point cloud symmetric across the YZ plane (normal = [1, 0, 0])
                half = rng.uniform(-0.5, 0.5, size=(32, 3)).astype(np.float32)
                mirrored = half.copy()
                mirrored[:, 0] = -mirrored[:, 0]
                pts = np.concatenate([half, mirrored], axis=0)
                grp = f.create_group(f"shape_{i:03d}")
                grp.create_dataset("points", data=pts)
                grp.create_dataset("planar_symmetries", data=np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
                grp.attrs["category"] = "box"
                grp.attrs["perturbation"] = "none"
    return root


def _write_tiny_config(path: Path, dataset_dir: Path) -> Path:
    cfg = {
        "seed_everything": 13,
        "trainer": {
            "accelerator": "cpu",
            "devices": 1,
            "precision": "32-true",
            "max_epochs": 1,
            "callbacks": [
                {
                    "class_path": "lightning.pytorch.callbacks.EarlyStopping",
                    "init_args": {"monitor": "val_loss", "patience": 5, "mode": "min"},
                },
                {
                    "class_path": "lightning.pytorch.callbacks.LearningRateMonitor",
                    "init_args": {"logging_interval": "epoch"},
                },
            ],
        },
        "model": {
            "encoder_type": "PointNetDense",
            "head_type": "dense",
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "amount_of_plane_normals_predicted": 4,
            "w_conf": 1.0,
            "w_vec": 1.0,
            "w_cent": 1.0,
            "w_rsd": 0.1,
            "input_channels": 3,
            "hidden_dim": 32,
            "use_conf_logits": True,
            "fused_optimizer": False,
        },
        "data": {
            "dataset_path": str(dataset_dir),
            "batch_size": 2,
            "n_workers": 0,
            "persistent_workers": False,
            "pin_memory": False,
            "shuffle": True,
            "transform": {"class_path": "src.dataset.transforms.IdentityTransform.IdentityTransform"},
            "val_transform": {"class_path": "src.dataset.transforms.IdentityTransform.IdentityTransform"},
        },
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def test_hard_blacklist_blocks_relela08_gpu0():
    with pytest.raises(RuntimeError, match="PROHIBIDA"):
        check_hard_blacklist("relela-08", 0)
    with pytest.raises(RuntimeError, match="PROHIBIDA"):
        check_hard_blacklist("relela-08.dcc.uchile.cl", 0)
    # GPU 1 on relela-08 is not hard-blocked
    check_hard_blacklist("relela-08", 1)


def test_preflight_blocks_low_disk_and_missing_config(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seed_everything: 1\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        run_preflight(
            hostname="relela-06",
            gpu_index=-1,
            run_dir=tmp_path / "run",
            config_path=tmp_path / "missing.yaml",
            min_free_gb=0.01,
            skip_gpu_check=True,
        )
    with pytest.raises(RuntimeError, match="Espacio libre insuficiente"):
        run_preflight(
            hostname="relela-06",
            gpu_index=-1,
            run_dir=tmp_path / "run",
            config_path=cfg,
            min_free_gb=999_999.0,
            skip_gpu_check=True,
        )


def test_local_dataset_cache_creates_ready_marker_and_reuses(tmp_path: Path):
    src_root = tmp_path / "fake_nfs"
    ds_src = _create_tiny_h5_dataset(src_root / "Tiny-Sym")
    cache_root = tmp_path / "cache"

    # Passing dataset name resolves from data_root -> copies into cache_root with .ready
    cached_dir, used_cache = prepare_local_dataset_cache("Tiny-Sym", cache_root=cache_root, data_root=src_root)
    assert used_cache is True
    assert (cached_dir / ".ready").is_file()
    assert (cached_dir / "train.h5").stat().st_size == (ds_src / "train.h5").stat().st_size

    # Second call hits warm cache even if source is untouched
    cached_dir2, used_cache2 = prepare_local_dataset_cache("Tiny-Sym", cache_root=cache_root, data_root=src_root)
    assert cached_dir2 == cached_dir and used_cache2 is True


def test_warm_cache_never_requests_exclusive_lock(tmp_path: Path, monkeypatch):
    """A 2nd run on the same node must not block on LOCK_EX while a sibling holds the shared read lock."""
    import scripts.run_experiment as rx

    src_root = tmp_path / "fake_nfs"
    _create_tiny_h5_dataset(src_root / "Tiny-Sym")
    cache_root = tmp_path / "cache"
    prepare_local_dataset_cache("Tiny-Sym", cache_root=cache_root, data_root=src_root)  # warm the cache

    def _no_lock(*_a, **_k):
        raise AssertionError("exclusive lock requested although the cache is already ready")

    monkeypatch.setattr(rx, "_acquire_file_lock", _no_lock)
    cached_dir, used_cache = prepare_local_dataset_cache("Tiny-Sym", cache_root=cache_root, data_root=src_root)
    assert used_cache is True and (cached_dir / ".ready").is_file()


def test_resume_selector_skips_corrupt_and_picks_highest_step(tmp_path: Path):
    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "checkpoints"
    rec_dir = run_dir / "recovery"
    ckpt_dir.mkdir(parents=True)
    rec_dir.mkdir(parents=True)

    # Corrupted last.ckpt (truncated garbage)
    (ckpt_dir / "last.ckpt").write_bytes(b"corrupted-partial-write" * 10)
    # Valid best.ckpt at step 10
    torch.save({"state_dict": {"w": torch.zeros(2)}, "global_step": 10}, ckpt_dir / "best.ckpt")
    # Valid recovery/last.ckpt at step 25 (freshest!)
    torch.save({"state_dict": {"w": torch.ones(2)}, "global_step": 25}, rec_dir / "last.ckpt")

    chosen = resolve_resume_checkpoint("auto", run_dir)
    assert chosen == rec_dir / "last.ckpt"


def test_end_to_end_cpu_train_eval_hub_sync_and_resume(tmp_path: Path):
    ds_dir = _create_tiny_h5_dataset(tmp_path / "data_src" / "Tiny-Sym")
    cfg_path = _write_tiny_config(tmp_path / "tiny.yaml", ds_dir)
    run_dir = tmp_path / "runs" / "smoke_exp" / "seed_17"
    hub_dir = tmp_path / "local_hub"
    local_host = short_hostname()

    # 1. Run 1 epoch + auto-eval + local hub sync
    parser = build_parser()
    args = parser.parse_args(
        [
            "--exp-id",
            "smoke_exp",
            "--seed",
            "17",
            "--config",
            str(cfg_path),
            "--gpu",
            "-1",
            "--accelerator",
            "cpu",
            "--dataset",
            "Tiny-Sym",
            "--data-root",
            str(tmp_path / "data_src"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--run-dir",
            str(run_dir),
            "--hub-primary",
            f"{local_host}:{hub_dir}",
            "--hub-secondary",
            "",
            "--min-free-gb",
            "0.01",
            "--max-epochs",
            "1",
            "--launched-by",
            "agent",
        ]
    )
    rc = run_experiment(args)
    assert rc == 0

    # Verify all contract files produced
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert status["state"] == "finished"
    assert status["hub_synced"] is True
    assert status["run_id"] == "smoke_exp/seed_17"
    assert meta["hub_synced"] is True
    assert meta["launched_by"] == "agent"
    assert meta["num_params"] > 0
    assert (run_dir / "config_resolved.yaml").is_file()
    assert (run_dir / "checkpoints" / "best.ckpt").is_file()
    # last.ckpt cleaned automatically after confirmed hub sync!
    assert not (run_dir / "checkpoints" / "last.ckpt").exists()

    # Verify metrics.csv has 1 epoch row
    with (run_dir / "metrics.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and int(rows[0]["epoch"]) == 0

    # Verify unified evaluator summary.json, predictions.npz & per_shape.csv were generated AND synced to hub!
    summary_local = run_dir / "eval" / "Tiny-Sym" / "summary.json"
    assert summary_local.is_file()
    assert (run_dir / "eval" / "Tiny-Sym" / "predictions.npz").is_file()
    assert (run_dir / "eval" / "Tiny-Sym" / "per_shape.csv").is_file()
    summary_payload = json.loads(summary_local.read_text(encoding="utf-8"))
    assert "mAP_symmetria" in summary_payload["metrics"]["all"]
    assert "mAP_standard" in summary_payload["metrics"]["all"]
    assert summary_payload["postprocess_params"]["mode"] == "dbscan"
    assert summary_payload["postprocess_params"]["cluster_rep"] == "mean"
    assert summary_payload["runtime"]["amp"] == "none"
    assert summary_payload["runtime"]["tf32"] is False

    hub_run = hub_dir / "smoke_exp" / "seed_17"
    assert (hub_run / "checkpoints" / "best.ckpt").is_file()
    assert (hub_run / "eval" / "Tiny-Sym" / "summary.json").is_file()
    assert (hub_run / "eval" / "Tiny-Sym" / "predictions.npz").is_file()
    assert (hub_run / "eval" / "Tiny-Sym" / "per_shape.csv").is_file()
    assert not (hub_run / "checkpoints" / "last.ckpt").exists()
    hub_status = json.loads((hub_run / "status.json").read_text(encoding="utf-8"))
    assert hub_status["state"] == "finished"

    # 2. Resume to max_epochs=2 using --resume auto (picks best.ckpt since last.ckpt was cleaned)
    args2 = parser.parse_args(
        [
            "--exp-id",
            "smoke_exp",
            "--seed",
            "17",
            "--config",
            str(cfg_path),
            "--gpu",
            "-1",
            "--accelerator",
            "cpu",
            "--dataset",
            "Tiny-Sym",
            "--data-root",
            str(tmp_path / "data_src"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--run-dir",
            str(run_dir),
            "--resume",
            "auto",
            "--min-free-gb",
            "0.01",
            "--max-epochs",
            "2",
            "--skip-eval",
            "--skip-hub-sync",
        ]
    )
    rc2 = run_experiment(args2)
    assert rc2 == 0
    meta2 = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta2["resumed_from"] is not None and meta2["resumed_from"].endswith("best.ckpt")


def test_instantiate_from_spec_coerces_pyyaml_scientific_strings():
    from lightning.pytorch.callbacks import EarlyStopping

    # PyYAML 1.1 parses unquoted '1e-4' (no decimal point) as str
    spec = {
        "class_path": "lightning.pytorch.callbacks.EarlyStopping",
        "init_args": {
            "monitor": "val_loss",
            "min_delta": "1e-4",
            "patience": 10,
            "mode": "min",
        },
    }
    cb = _instantiate_from_spec(spec)
    assert isinstance(cb, EarlyStopping)
    # Lightning negates min_delta when mode='min'; reaching here proves '1e-4' was cast to float
    assert isinstance(cb.min_delta, float) and abs(cb.min_delta) == pytest.approx(1e-4)

    nested = _instantiate_from_spec(
        {
            "learning_rate": "3e-4",
            "weight_decay": "1e-5",
            "neg_sci": "-2.5E+2",
            "exp_id": "E20",
            "precision": "16-mixed",
            "plain_str": "val_loss",
        }
    )
    assert nested["learning_rate"] == pytest.approx(3e-4)
    assert nested["weight_decay"] == pytest.approx(1e-5)
    assert nested["neg_sci"] == pytest.approx(-250.0)
    assert nested["exp_id"] == "E20"
    assert nested["precision"] == "16-mixed"
    assert nested["plain_str"] == "val_loss"


def test_resolve_eval_h5_supports_scanobject_variants(tmp_path: Path):
    data_root = tmp_path / "data"
    cache_root = tmp_path / "cache"

    for dir_name, h5_name in [
        ("ScanObject-Clean", "scanobject.h5"),
        ("ScanObject-BG", "scanobject_bg.h5"),
        ("ShapeNet-850", "shapenet.h5"),
    ]:
        d = data_root / dir_name
        d.mkdir(parents=True)
        (d / h5_name).write_bytes(b"dummy-h5-bytes")
        ds_name, resolved = _resolve_eval_h5(dir_name, cache_root=cache_root, data_root=data_root)
        assert ds_name == dir_name
        assert resolved.name == h5_name


def test_init_from_checkpoint_loads_weights_only_and_yields_to_resume(tmp_path: Path):
    ds_dir = _create_tiny_h5_dataset(tmp_path / "data_src" / "Tiny-Sym")
    base_cfg_path = _write_tiny_config(tmp_path / "base.yaml", ds_dir)
    base_run_dir = tmp_path / "runs" / "base_exp" / "seed_13"
    ft_run_dir = tmp_path / "runs" / "ft_exp" / "seed_13"

    parser = build_parser()
    # 1. Train base run for 2 epochs so its checkpoint has epoch > 0 and LR=1e-3
    base_args = parser.parse_args(
        [
            "--exp-id",
            "base_exp",
            "--seed",
            "13",
            "--config",
            str(base_cfg_path),
            "--gpu",
            "-1",
            "--accelerator",
            "cpu",
            "--dataset",
            "Tiny-Sym",
            "--data-root",
            str(tmp_path / "data_src"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--run-dir",
            str(base_run_dir),
            "--min-free-gb",
            "0.01",
            "--max-epochs",
            "2",
            "--skip-eval",
            "--skip-hub-sync",
        ]
    )
    assert run_experiment(base_args) == 0
    base_ckpt = base_run_dir / "checkpoints" / "best.ckpt"
    assert base_ckpt.is_file()

    # 2. Fine-tuning YAML with fresh LR=5e-5 (as PyYAML string '5e-5'!) & max_epochs=1
    ft_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    ft_cfg["model"]["learning_rate"] = "5e-5"
    ft_cfg["trainer"]["max_epochs"] = 1
    ft_cfg_path = tmp_path / "ft.yaml"
    ft_cfg_path.write_text(yaml.safe_dump(ft_cfg, sort_keys=False), encoding="utf-8")

    ft_args = parser.parse_args(
        [
            "--exp-id",
            "ft_exp",
            "--seed",
            "13",
            "--config",
            str(ft_cfg_path),
            "--gpu",
            "-1",
            "--accelerator",
            "cpu",
            "--dataset",
            "Tiny-Sym",
            "--data-root",
            str(tmp_path / "data_src"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--run-dir",
            str(ft_run_dir),
            "--resume",
            "auto",
            "--init-from-checkpoint",
            str(base_ckpt),
            "--min-free-gb",
            "0.01",
            "--max-epochs",
            "1",
            "--skip-eval",
            "--skip-hub-sync",
        ]
    )
    assert run_experiment(ft_args) == 0

    # Verify fine-tune started fresh at epoch 0 with fresh LR=5e-5 and recorded init_from_checkpoint
    ft_meta = json.loads((ft_run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert ft_meta["init_from_checkpoint"] == str(base_ckpt)
    assert ft_meta["resumed_from"] is None
    with (ft_run_dir / "metrics.csv").open("r", encoding="utf-8") as fh:
        ft_rows = list(csv.DictReader(fh))
    assert len(ft_rows) == 1
    assert int(ft_rows[0]["epoch"]) == 0
    ft_ckpt_payload = torch.load(ft_run_dir / "checkpoints" / "best.ckpt", map_location="cpu", weights_only=False)
    assert ft_ckpt_payload["hyper_parameters"]["learning_rate"] == pytest.approx(5e-5)
    assert ft_ckpt_payload["epoch"] == 0  # fresh epoch 0 from fine-tuning (not base's epoch 1/2!)

    # 3. Re-running with BOTH --resume auto AND --init-from-checkpoint once ft_run_dir has a checkpoint:
    #    --resume auto MUST take precedence over --init-from-checkpoint!
    ft_resume_args = parser.parse_args(
        [
            "--exp-id",
            "ft_exp",
            "--seed",
            "13",
            "--config",
            str(ft_cfg_path),
            "--gpu",
            "-1",
            "--accelerator",
            "cpu",
            "--dataset",
            "Tiny-Sym",
            "--data-root",
            str(tmp_path / "data_src"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--run-dir",
            str(ft_run_dir),
            "--resume",
            "auto",
            "--init-from-checkpoint",
            str(base_ckpt),
            "--min-free-gb",
            "0.01",
            "--max-epochs",
            "2",
            "--skip-eval",
            "--skip-hub-sync",
        ]
    )
    assert run_experiment(ft_resume_args) == 0
    ft_meta2 = json.loads((ft_run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert ft_meta2["resumed_from"] is not None and str(ft_run_dir) in ft_meta2["resumed_from"]
    assert ft_meta2["init_from_checkpoint"] is None


class _InterruptAtBatch(Callback):
    """Raise KeyboardInterrupt mid-epoch (what SIGINT/SIGTERM does inside `trainer.fit()`)."""

    def __init__(self, epoch: int = 1, batch_idx: int = 0) -> None:
        self.epoch = int(epoch)
        self.batch_idx = int(batch_idx)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if trainer.current_epoch == self.epoch and batch_idx == self.batch_idx:
            raise KeyboardInterrupt("simulated /stop (SIGINT)")


def test_interrupted_fit_is_not_evaluated_synced_or_marked_finished(tmp_path: Path, monkeypatch):
    """Lightning swallows KeyboardInterrupt in fit(); the runner must still stop as 'interrupted' (rc=130)."""
    import scripts.run_experiment as rx

    ds_dir = _create_tiny_h5_dataset(tmp_path / "data_src" / "Tiny-Sym")
    cfg_path = _write_tiny_config(tmp_path / "tiny.yaml", ds_dir)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["trainer"]["max_epochs"] = 3
    cfg["trainer"]["callbacks"].append(
        {"class_path": f"{__name__}._InterruptAtBatch", "init_args": {"epoch": 1, "batch_idx": 0}}
    )
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    eval_calls: list[object] = []
    sync_calls: list[object] = []
    monkeypatch.setattr(rx, "run_post_train_evaluations", lambda *a, **k: eval_calls.append((a, k)))
    monkeypatch.setattr(rx, "sync_run_with_failover", lambda *a, **k: sync_calls.append((a, k)) or (True, "x", []))

    run_dir = tmp_path / "runs" / "int_exp" / "seed_5"
    hub_dir = tmp_path / "local_hub"
    args = build_parser().parse_args(
        [
            "--exp-id", "int_exp",
            "--seed", "5",
            "--config", str(cfg_path),
            "--gpu", "-1",
            "--accelerator", "cpu",
            "--dataset", "Tiny-Sym",
            "--data-root", str(tmp_path / "data_src"),
            "--cache-dir", str(tmp_path / "cache"),
            "--run-dir", str(run_dir),
            "--hub-primary", f"{short_hostname()}:{hub_dir}",
            "--hub-secondary", "",
            "--min-free-gb", "0.01",
            "--max-epochs", "3",
            "--backup-interval-min", "0",
        ]
    )
    rc = run_experiment(args)

    assert rc == 130
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert status["state"] == "interrupted"
    assert not status["hub_synced"]
    assert not meta["hub_synced"]
    assert meta["end_utc"] is not None
    # Epoch 0 completed -> last.ckpt (resume point) must survive untouched
    assert (run_dir / "checkpoints" / "last.ckpt").is_file()
    assert (run_dir / "checkpoints" / "best.ckpt").is_file()
    assert eval_calls == [] and sync_calls == []
    assert not hub_dir.exists()
    assert not (run_dir / "eval").exists()


def test_resume_auto_skips_finished_run_unless_extended_or_forced(tmp_path: Path):
    """A chained job / bot /resume on a finished run must exit 0 without training again."""
    from scripts.run_experiment import finished_run_skip_reason

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    parser = build_parser()
    base = ["--exp-id", "x", "--seed", "29", "--config", "c.yaml", "--dataset", "d", "--run-dir", str(run_dir)]

    def _args(*extra: str):
        return parser.parse_args(base + list(extra))

    # no status.json yet -> proceed
    assert finished_run_skip_reason(run_dir, _args("--resume", "auto")) is None
    (run_dir / "status.json").write_text(json.dumps({"state": "interrupted", "epoch": 40, "max_epochs": 200}))
    assert finished_run_skip_reason(run_dir, _args("--resume", "auto")) is None  # interrupted -> resume
    (run_dir / "status.json").write_text(json.dumps({"state": "finished", "epoch": 150, "max_epochs": 200}))
    assert finished_run_skip_reason(run_dir, _args("--resume", "auto")) is not None  # early-stopped
    assert finished_run_skip_reason(run_dir, _args("--resume", "auto", "--max-epochs", "200")) is not None
    assert finished_run_skip_reason(run_dir, _args("--resume", "auto", "--max-epochs", "300")) is None  # extend
    assert finished_run_skip_reason(run_dir, _args("--resume", "auto", "--rerun-finished")) is None
    assert finished_run_skip_reason(run_dir, _args()) is None  # no --resume: caller's explicit choice


def test_run_dir_owned_by_another_run_is_refused(tmp_path: Path):
    """Copy-paste error in a job script: two runs must never share a run dir."""
    from scripts.run_experiment import acquire_run_dir_lock, foreign_run_dir_reason

    run_dir = tmp_path / "I10c_e16_ctrl" / "seed_17"
    run_dir.mkdir(parents=True)
    assert foreign_run_dir_reason(run_dir, "I10c_e16_warmup5/seed_17") is None  # empty dir
    (run_dir / "status.json").write_text(json.dumps({"run_id": "I10c_e16_ctrl/seed_17", "state": "running"}))
    assert foreign_run_dir_reason(run_dir, "I10c_e16_ctrl/seed_17") is None  # its own dir
    assert foreign_run_dir_reason(run_dir, "I10c_e16_warmup5/seed_17") is not None

    try:
        import fcntl  # noqa: F401
    except ImportError:
        return  # Windows: locking is a no-op
    first = acquire_run_dir_lock(run_dir)
    assert first not in (None, False)
    import subprocess
    import sys

    code = (
        "import sys; from pathlib import Path; sys.path.insert(0, '.');"
        "from scripts.run_experiment import acquire_run_dir_lock;"
        f"print(acquire_run_dir_lock(Path(r'{run_dir}')) is False)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
    first.close()
