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

from scripts.run_experiment import (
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

    # Verify unified evaluator summary.json was generated AND synced to hub!
    summary_local = run_dir / "eval" / "Tiny-Sym" / "summary.json"
    assert summary_local.is_file()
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
