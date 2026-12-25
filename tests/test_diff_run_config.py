"""scripts/diff_run_config.py: only declared differences between two runs."""

from __future__ import annotations

import json
from pathlib import Path

import yaml


def _fake_run(folder: Path, *, seed: int = 13, w_rsd: float = 0.1, lr=1e-4, meta: dict | None = None) -> Path:
    folder.mkdir(parents=True)
    cfg = {
        "seed_everything": seed,
        "trainer": {"max_epochs": 200, "precision": "16-mixed"},
        "model": {"learning_rate": lr, "w_rsd": w_rsd},
        "data": {"dataset_path": str(folder), "batch_size": 64},
    }
    (folder / "config_resolved.yaml").write_text(yaml.safe_dump(cfg))
    base = {"dataset_name": "Symmetria-Hard-100k-preproc", "init_from_checkpoint": None, "git_commit": "aaa"}
    (folder / "run_meta.json").write_text(json.dumps(base | (meta or {})))
    return folder


def test_diff_run_config(tmp_path: Path, capsys):
    from scripts.diff_run_config import main

    ref = _fake_run(tmp_path / "ref")
    assert main([str(_fake_run(tmp_path / "seed", seed=17)), str(ref)]) == 0  # seed and paths may differ
    assert main([str(_fake_run(tmp_path / "text_lr", lr="1e-4")), str(ref)]) == 0  # '1e-4' == 0.0001

    rsd = _fake_run(tmp_path / "rsd", w_rsd=0.3)
    assert main([str(rsd), str(ref)]) == 1
    assert "model.w_rsd" in capsys.readouterr().out
    assert main([str(rsd), str(ref), "--allow", "model.w_rsd"]) == 0

    both = _fake_run(tmp_path / "both", w_rsd=0.3, lr=3e-4)
    assert main([str(both), str(ref), "--allow", "model.w_rsd"]) == 1  # the A-2 mistake
    assert main([str(both), str(ref), "--allow", "model.*"]) == 0

    other_data = _fake_run(tmp_path / "data", meta={"dataset_name": "Symmetria-Easy-100k-preproc"})
    assert main([str(other_data), str(ref)]) == 1


def test_diff_run_config_reports_keys_missing_on_one_side_and_unused_allow(tmp_path: Path, capsys):
    from scripts.diff_run_config import main

    ref = _fake_run(tmp_path / "ref")
    new = _fake_run(tmp_path / "new")
    cfg = yaml.safe_load((new / "config_resolved.yaml").read_text())
    cfg["model"]["warmup_epochs"] = 5
    (new / "config_resolved.yaml").write_text(yaml.safe_dump(cfg))
    assert main([str(new), str(ref)]) == 1
    assert "model.warmup_epochs" in capsys.readouterr().out
    # declaring a change that did not happen is also a mistake (wrong YAML launched)
    assert main([str(new), str(ref), "--allow", "model.warmup_epochs", "model.w_rsd"]) == 1
    assert main([str(tmp_path / "nope"), str(ref)]) == 2


def test_diff_run_config_allows_keys_with_brackets(tmp_path: Path):
    from scripts.diff_run_config import main

    runs = [_fake_run(tmp_path / name) for name in ("ref", "new")]
    for run, patience in zip(runs, (50, 20)):
        cfg = yaml.safe_load((run / "config_resolved.yaml").read_text())
        cfg["trainer"]["callbacks"] = [{"class_path": "EarlyStopping", "init_args": {"patience": patience}}]
        (run / "config_resolved.yaml").write_text(yaml.safe_dump(cfg))
    key = "trainer.callbacks[0].init_args.patience"
    assert main([str(runs[1]), str(runs[0])]) == 1
    assert main([str(runs[1]), str(runs[0]), "--allow", key]) == 0
