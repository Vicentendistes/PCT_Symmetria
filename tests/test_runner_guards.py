"""Guards of scripts/run_experiment.py that protect finished checkpoints and GPUs.

IDs (A-6, A-7...) refer to paper_hub/12_auditoria_consultor.md.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint

import scripts.run_experiment as runner
from scripts.run_experiment import build_parser, resolve_resume_checkpoint, resolve_training_config, run_experiment
from src.model.LightningSymmetryModel import LightningSymmetryModel
from tests.test_run_experiment import _create_tiny_h5_dataset, _write_tiny_config


@pytest.fixture()
def tiny(tmp_path: Path):
    """Return (run_dir, launch) where launch(*extra) runs the runner on a tiny CPU dataset."""
    ds_dir = _create_tiny_h5_dataset(tmp_path / "data_src" / "Tiny-Sym")
    cfg_path = _write_tiny_config(tmp_path / "tiny.yaml", ds_dir)
    run_dir = tmp_path / "runs" / "exp" / "seed_17"

    def launch(*extra: str, run_dir: Path = run_dir) -> int:
        base = [
            "--exp-id", "exp", "--seed", "17", "--config", str(cfg_path), "--gpu", "-1", "--accelerator", "cpu",
            "--dataset", str(ds_dir), "--cache-dir", str(tmp_path / "cache"), "--run-dir", str(run_dir),
            "--min-free-gb", "0.01", "--skip-eval", "--skip-hub-sync",
        ]  # fmt: skip
        return run_experiment(build_parser().parse_args([*base, *extra]))

    return run_dir, launch


def _snapshot(folder: Path) -> dict[str, str]:
    """{relative path: sha256} of every file except the lock."""
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != ".run.lock"
    }


# --- A-6: never destroy the checkpoints of a previous run ---------------------------------------


def test_relaunch_without_resume_keeps_best(tiny):
    run_dir, launch = tiny
    assert launch("--max-epochs", "1") == 0
    before = _snapshot(run_dir)
    assert "checkpoints/best.ckpt" in before

    assert launch("--max-epochs", "1") != 0
    assert _snapshot(run_dir) == before  # not a single file changed, status.json included


def test_overwrite_archives_previous_run(tiny):
    run_dir, launch = tiny
    assert launch("--max-epochs", "1") == 0
    before = _snapshot(run_dir)

    assert launch("--max-epochs", "1", "--overwrite") == 0
    archives = [p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("_prev_")]
    assert len(archives) == 1
    assert _snapshot(archives[0]) == before
    assert (run_dir / "checkpoints" / "best.ckpt").is_file()
    assert len((run_dir / "metrics.csv").read_text().splitlines()) == 2  # header + 1 epoch: a fresh file


def test_overwrite_and_resume_are_contradictory(tiny):
    run_dir, launch = tiny
    assert launch("--max-epochs", "1") == 0
    before = _snapshot(run_dir)
    assert launch("--max-epochs", "2", "--overwrite", "--resume", "auto") != 0
    assert _snapshot(run_dir) == before


def test_explicit_resume_from_outside_does_not_replace_existing_run(tiny, tmp_path: Path):
    run_dir, launch = tiny
    other = tmp_path / "runs" / "other_copy" / "seed_17"
    assert launch("--max-epochs", "1") == 0
    assert launch("--max-epochs", "1", run_dir=other) == 0
    before = _snapshot(run_dir)
    assert launch("--max-epochs", "2", "--resume", str(other / "checkpoints" / "best.ckpt")) != 0
    assert _snapshot(run_dir) == before


def test_resume_auto_with_only_unreadable_checkpoints_aborts(tiny, tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_resume_checkpoint("auto", empty) is None  # first leg of a chain: start from scratch

    run_dir, launch = tiny
    (run_dir / "checkpoints").mkdir(parents=True)
    broken = run_dir / "checkpoints" / "best.ckpt"
    broken.write_bytes(b"truncated" * 100)
    with pytest.raises(RuntimeError, match="legible"):
        resolve_resume_checkpoint("auto", run_dir)
    assert launch("--max-epochs", "1", "--resume", "auto") != 0
    assert broken.read_bytes() == b"truncated" * 100


# --- A-7: --dry-run leaves no trace -------------------------------------------------------------


def test_dry_run_writes_nothing_and_real_launch_trains(tiny, tmp_path: Path):
    run_dir, launch = tiny
    before = _snapshot(tmp_path)
    assert launch("--max-epochs", "1", "--dry-run", "--resume", "auto") == 0
    assert _snapshot(tmp_path) == before
    assert not run_dir.exists()

    assert launch("--max-epochs", "1", "--resume", "auto") == 0
    assert (run_dir / "checkpoints" / "best.ckpt").is_file()


def test_dry_run_on_finished_run_keeps_its_files(tiny):
    run_dir, launch = tiny
    assert launch("--max-epochs", "1") == 0
    before = _snapshot(run_dir)
    launch("--max-epochs", "2", "--dry-run", "--resume", "auto")
    assert _snapshot(run_dir) == before


def test_dry_run_reports_missing_dataset_without_copying(tiny, tmp_path: Path):
    _, launch = tiny
    before = _snapshot(tmp_path)
    assert launch("--dry-run", "--dataset", "No-Existe", "--data-root", str(tmp_path / "data_src")) != 0
    assert launch("--dry-run", "--dataset", "Tiny-Sym", "--data-root", str(tmp_path / "data_src")) == 0
    assert _snapshot(tmp_path) == before  # valid remote dataset: checked, not copied to the cache


# --- A-10: the GPU that is checked is the GPU that is used --------------------------------------


@pytest.mark.parametrize(
    ("gpu", "env", "expected"),
    [
        (1, {}, "1"),  # unset: pin it
        (0, {}, "0"),
        (1, {"CUDA_VISIBLE_DEVICES": "1"}, "1"),  # relela-bot exports the same index
        (0, {"CUDA_VISIBLE_DEVICES": "3", "SLURM_JOB_ID": "46281"}, "3"),  # CENIA: SLURM decides
        (0, {"SLURM_JOB_ID": "46281"}, None),
        (-1, {}, None),  # CPU
    ],
)
def test_pin_visible_gpu(gpu, env, expected):
    assert runner.pin_visible_gpu(gpu, env) is None
    assert env.get("CUDA_VISIBLE_DEVICES") == expected


@pytest.mark.parametrize("visible", ["0", "0,1", "", "GPU-1a2b"])
def test_pin_visible_gpu_conflict_outside_slurm(visible):
    env = {"CUDA_VISIBLE_DEVICES": visible}
    assert runner.pin_visible_gpu(1, env) is not None
    assert env == {"CUDA_VISIBLE_DEVICES": visible}


def test_gpu_conflict_aborts_before_writing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    run_dir = tmp_path / "exp" / "seed_1"
    args = build_parser().parse_args(
        ["--exp-id", "exp", "--seed", "1", "--config", "c.yaml", "--dataset", "d", "--gpu", "1", "--run-dir", str(run_dir)]
    )
    assert run_experiment(args) == 2
    assert not run_dir.exists()


# --- A-8: extending a run never raises the learning rate ----------------------------------------


def _lr_curve(max_epochs: int, resume: dict | None = None, **hparams) -> tuple[list[float], dict]:
    """LR of each epoch as Lightning drives it; `resume` = {"opt","sch"} of a previous curve."""
    model = LightningSymmetryModel(
        encoder_type="PointNetDense", hidden_dim=32, amount_of_plane_normals_predicted=4, learning_rate=1e-4, **hparams
    )
    model._trainer = type("T", (), {"max_epochs": max_epochs, "gradient_clip_val": None})()
    conf = model.configure_optimizers()
    opt, sch = conf["optimizer"], conf["lr_scheduler"]["scheduler"]
    if resume:
        opt.load_state_dict(resume["opt"])
        sch.load_state_dict(resume["sch"])
    lrs = []
    for _ in range(sch.last_epoch, max_epochs):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    return lrs, {"opt": opt.state_dict(), "sch": sch.state_dict()}


@pytest.mark.parametrize("hparams", [{}, {"warmup_epochs": 5}, {"warmup_epochs": 5, "lr_schedule_epochs": 20}])
def test_extend_max_epochs_lr_monotone(hparams):
    first, state = _lr_curve(20, **hparams)
    extended, _ = _lr_curve(50, resume=state, **hparams)
    lrs = first + extended
    assert len(lrs) == 50
    peak = lrs.index(max(lrs))
    assert all(b <= a + 1e-12 for a, b in zip(lrs[peak:], lrs[peak + 1 :]))
    assert lrs[-1] == pytest.approx(1e-6, rel=1e-3)


def test_default_lr_schedule_is_bitwise_unchanged():
    """Seeds launched before and after this fix must stay comparable."""
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=1e-4)
    ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=1e-6)
    expected = []
    for _ in range(200):
        expected.append(opt.param_groups[0]["lr"])
        opt.step()
        ref.step()
    assert _lr_curve(200)[0] == expected


def test_checkpoints_saved_before_the_fix_still_load():
    """State of torch's CosineAnnealingLR and of LambdaLR with a plain function (stored as None)."""
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=1e-4)
    old_cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1e-6).state_dict()
    old_lambda = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0).state_dict()
    for old, hparams in [(old_cos, {}), (old_lambda, {"warmup_epochs": 5, "lr_schedule_epochs": 20})]:
        model = LightningSymmetryModel(encoder_type="PointNetDense", hidden_dim=32, amount_of_plane_normals_predicted=4, **hparams)
        model._trainer = type("T", (), {"max_epochs": 20, "gradient_clip_val": None})()
        model.configure_optimizers()["lr_scheduler"]["scheduler"].load_state_dict(old)


# --- A-9: resuming in a moved folder keeps the best checkpoint ----------------------------------


def _ckpt_callback(folder: Path, cls=None) -> ModelCheckpoint:
    make = cls or runner.build_checkpoint_callback
    if make is ModelCheckpoint:
        return ModelCheckpoint(
            dirpath=str(folder), filename="best", monitor="val_loss", mode="min",
            save_top_k=1, save_last=True, enable_version_counter=False,
        )  # fmt: skip
    return make(folder)


def _saved_state(folder: Path, score: float) -> dict:
    """State that Lightning stores inside best.ckpt/last.ckpt when `score` was the best val_loss."""
    folder.mkdir(parents=True, exist_ok=True)
    best = str(folder / "best.ckpt")
    cb = _ckpt_callback(folder, ModelCheckpoint)
    value = torch.tensor(score)
    state = cb.state_dict() | {
        "best_model_score": value, "current_score": value, "best_model_path": best, "kth_best_model_path": best,
        "kth_value": value, "best_k_models": {best: value}, "last_model_path": str(folder / "last.ckpt"),
    }  # fmt: skip
    payload = {"state_dict": {}, "global_step": 1, "callbacks": {cb.state_key: state}}
    torch.save(payload, folder / "best.ckpt")
    return state


def test_checkpoint_callback_reads_old_state_key(tmp_path: Path):
    """The key must not change, or the state of every existing checkpoint would be ignored."""
    assert _ckpt_callback(tmp_path).state_key == _ckpt_callback(tmp_path, ModelCheckpoint).state_key


def test_moved_dir_restores_best(tmp_path: Path):
    state = _saved_state(tmp_path / "old", 0.005)
    (tmp_path / "old").rename(tmp_path / "new")
    cb = _ckpt_callback(tmp_path / "new")
    cb.load_state_dict(state)
    best = str(tmp_path / "new" / "best.ckpt")
    assert cb.best_model_path == best and cb.kth_best_model_path == best
    assert list(cb.best_k_models) == [best]
    assert float(cb.best_model_score) == pytest.approx(0.005)
    assert float(cb.kth_value) == pytest.approx(0.005)


def test_moved_dir_without_best_brings_the_old_one(tmp_path: Path):
    """--resume /old/last.ckpt --run-dir /new: the best model so far must exist in the new folder."""
    state = _saved_state(tmp_path / "old", 0.005)
    new = tmp_path / "new"
    new.mkdir()
    cb = _ckpt_callback(new)
    cb.load_state_dict(state)
    assert (new / "best.ckpt").read_bytes() == (tmp_path / "old" / "best.ckpt").read_bytes()
    assert (tmp_path / "old" / "best.ckpt").is_file()
    assert cb.best_model_path == str(new / "best.ckpt")


def test_moved_dir_uses_the_score_of_the_file_it_has(tmp_path: Path):
    """A hub mirror can hold an older best.ckpt than the one last.ckpt remembers."""
    _saved_state(tmp_path / "new", 0.009)
    state = _saved_state(tmp_path / "old", 0.005)
    (tmp_path / "old" / "best.ckpt").unlink()
    cb = _ckpt_callback(tmp_path / "new")
    cb.load_state_dict(state)
    assert float(cb.best_model_score) == pytest.approx(0.009)
    assert float(cb.kth_value) == pytest.approx(0.009)


def test_resume_moved_dir_keeps_best_end_to_end(tiny):
    run_dir, launch = tiny
    assert launch("--max-epochs", "1") == 0
    ckpt = run_dir / "checkpoints" / "best.ckpt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    (key,) = [k for k in payload["callbacks"] if k.startswith("ModelCheckpoint")]
    state = payload["callbacks"][key]
    unbeatable = torch.tensor(-1.0)
    state["best_model_score"] = state["kth_value"] = unbeatable
    state["best_k_models"] = {k: unbeatable for k in state["best_k_models"]}
    torch.save(payload, ckpt)
    before = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    moved = run_dir.parent.parent / "moved" / "seed_17"
    moved.parent.mkdir()
    run_dir.rename(moved)
    assert launch("--max-epochs", "3", "--resume", "auto", run_dir=moved) == 0
    assert hashlib.sha256((moved / "checkpoints" / "best.ckpt").read_bytes()).hexdigest() == before


# --- M-12: quoted booleans ----------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["false", "True", "no", " off "])
def test_quoted_boolean_is_rejected(tmp_path: Path, bad: str):
    raw = {"model": {"gpu_random_rotation": bad}, "trainer": {}, "data": {}}
    with pytest.raises(ValueError, match="model.gpu_random_rotation"):
        resolve_training_config(raw, seed=1, dataset_path=tmp_path)
    nested = {"trainer": {"callbacks": [{"class_path": "x.Y", "init_args": {"verbose": bad}}]}}
    with pytest.raises(ValueError, match=r"trainer.callbacks\[0\].init_args.verbose"):
        resolve_training_config(nested, seed=1, dataset_path=tmp_path)


def test_every_paper_config_still_resolves(tmp_path: Path):
    configs = sorted((runner.REPO_ROOT / "configs" / "paper").rglob("*.yaml"))
    assert configs
    for path in configs:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "model" in raw:
            resolve_training_config(raw, seed=13, dataset_path=tmp_path)
