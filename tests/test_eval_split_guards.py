"""Guards of the evaluation splits (audit M-10 and A-4).

M-10: an evaluation must never silently use ``train.h5`` or ``last.ckpt``.
A-4: evaluating ``valid.h5`` must never overwrite the results of ``test.h5``, and must always
keep its predictions (every threshold / post-processing choice has to be made on them).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml
from lightning.pytorch.callbacks import Callback

import scripts.run_experiment as rx
from src.metrics.evaluate import main as evaluate_cli_main
from tests.test_carril6_traceability import _save_tiny_dense_ckpt
from tests.test_run_experiment import _create_tiny_h5_dataset, _write_tiny_config


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory) -> Path:
    return _save_tiny_dense_ckpt(tmp_path_factory.mktemp("ckpt") / "dense.ckpt")


def _dataset(root: Path, *splits: str) -> Path:
    """Tiny dataset holding only ``splits`` (each one with a different number of shapes)."""
    _create_tiny_h5_dataset(root, n_train=4, n_val=3, n_test=2)
    for f in root.glob("*.h5"):
        if f.stem not in splits:
            f.unlink()
    return root


def _cli(ckpt: Path, h5: Path, out: Path, *extra: str) -> int:
    return evaluate_cli_main(
        ["--checkpoint", str(ckpt), "--dataset", str(h5), "--output-dir", str(out), "--device", "cpu",
         "--batch-size", "2", "--workers", "0", "--post-conf-threshold", "0.0", "--quiet", *extra]
    )


def _run_evals(ckpt: Path, tmp_path: Path, specs: list[str]) -> list[Path]:
    return rx.run_post_train_evaluations(
        checkpoint_path=ckpt, eval_datasets=specs, run_dir=tmp_path / "run", run_id="exp/seed_13",
        cache_root=tmp_path / "cache", data_root=tmp_path / "data", device="cpu",
    )


def _num_shapes(summary: Path) -> int:
    return json.loads(summary.read_text(encoding="utf-8"))["traceability"]["num_shapes"]


# ---------------------------------------------------------------------------
# M-10 · never train.h5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("splits", [("train",), ("train", "valid"), ("valid",)])
def test_eval_never_uses_train(tmp_path: Path, splits):
    """Without test.h5 the runner must fail, not pick the first .h5 of the folder."""
    _dataset(tmp_path / "data" / "Tiny-Sym", *splits)
    with pytest.raises(FileNotFoundError, match="test.h5"):
        rx._resolve_eval_h5("Tiny-Sym", cache_root=tmp_path / "cache", data_root=tmp_path / "data")


def test_eval_rejects_explicit_train_file(tmp_path: Path, tiny_ckpt: Path):
    train = _dataset(tmp_path / "data" / "Tiny-Sym", "train", "test") / "train.h5"
    with pytest.raises(ValueError, match="train"):
        rx._resolve_eval_h5(str(train), cache_root=tmp_path / "cache", data_root=tmp_path / "data")
    with pytest.raises(ValueError, match="allow-train-split"):
        _cli(tiny_ckpt, train, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    # A deliberate train evaluation (e.g. to measure overfitting) needs the explicit flag
    assert _cli(tiny_ckpt, train, tmp_path / "out_train", "--allow-train-split") == 0


# ---------------------------------------------------------------------------
# M-10 · never last.ckpt
# ---------------------------------------------------------------------------


class _DropBestAtFitEnd(Callback):
    """Leaves the run with only ``last.ckpt`` (what happened when ``best`` was saved elsewhere)."""

    def on_fit_end(self, trainer, pl_module) -> None:
        (Path(trainer.default_root_dir) / "checkpoints" / "best.ckpt").unlink()


def test_missing_best_ckpt_fails_loudly_instead_of_evaluating_last(tmp_path: Path, monkeypatch):
    ds = _create_tiny_h5_dataset(tmp_path / "data" / "Tiny-Sym")
    cfg_path = _write_tiny_config(tmp_path / "tiny.yaml", ds)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["trainer"]["callbacks"].append({"class_path": f"{__name__}._DropBestAtFitEnd", "init_args": {}})
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    evaluated: list[Path] = []
    monkeypatch.setattr(rx, "run_post_train_evaluations", lambda **k: evaluated.append(k["checkpoint_path"]))

    run_dir = tmp_path / "runs" / "exp" / "seed_5"
    rc = rx.run_experiment(rx.build_parser().parse_args(
        ["--exp-id", "exp", "--seed", "5", "--config", str(cfg_path), "--gpu", "-1", "--accelerator", "cpu",
         "--dataset", "Tiny-Sym", "--data-root", str(tmp_path / "data"), "--cache-dir", str(tmp_path / "cache"),
         "--run-dir", str(run_dir), "--min-free-gb", "0.01", "--max-epochs", "1", "--skip-hub-sync"]))

    assert evaluated == [], "last.ckpt was evaluated as if it were the best checkpoint"
    assert rc == 1
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed" and "best.ckpt" in status["last_error"]
    assert (run_dir / "checkpoints" / "last.ckpt").is_file()  # nothing trained is lost


def test_best_ckpt_is_found_when_the_run_dir_was_moved(tmp_path: Path):
    """A stale ``best_model_path`` must resolve to the run's own best.ckpt, never to last.ckpt."""
    (tmp_path / "best.ckpt").write_bytes(b"b")
    (tmp_path / "last.ckpt").write_bytes(b"l")
    stale = str(tmp_path / "old_place" / "best.ckpt")
    assert rx.select_eval_checkpoint(stale, tmp_path) == tmp_path / "best.ckpt"


# ---------------------------------------------------------------------------
# A-4 · valid and test never share a folder; valid always keeps its predictions
# ---------------------------------------------------------------------------


def test_valid_never_overwrites_test_in_the_runner(tmp_path: Path, tiny_ckpt: Path):
    ds = _dataset(tmp_path / "data" / "Tiny-Sym", "train", "valid", "test")
    test_s, valid_s = _run_evals(tiny_ckpt, tmp_path, [str(ds / "test.h5"), str(ds / "valid.h5")])
    assert test_s.parent != valid_s.parent
    assert (_num_shapes(test_s), _num_shapes(valid_s)) == (2, 3)
    assert test_s.parent.name == "Tiny-Sym"  # unchanged: existing runs keep their layout
    assert valid_s.parent.name == "Tiny-Sym_valid"
    assert (valid_s.parent / "predictions.npz").is_file()


def test_runner_accepts_valid_suffix_on_dataset_names(tmp_path: Path, tiny_ckpt: Path):
    """``--eval-datasets "Tiny-Sym,Tiny-Sym:valid"`` saves both splits of a cached dataset."""
    _dataset(tmp_path / "data" / "Tiny-Sym", "train", "valid", "test")
    test_s, valid_s = _run_evals(tiny_ckpt, tmp_path, ["Tiny-Sym", "Tiny-Sym:valid"])
    assert (_num_shapes(test_s), _num_shapes(valid_s)) == (2, 3)
    assert (test_s.parent.name, valid_s.parent.name) == ("Tiny-Sym", "Tiny-Sym_valid")


def test_runner_refuses_two_evaluations_with_the_same_folder(tmp_path: Path, tiny_ckpt: Path):
    a = _dataset(tmp_path / "data" / "A" / "fold_0", "test")
    b = _dataset(tmp_path / "data" / "B" / "fold_0", "test")
    with pytest.raises(ValueError, match="misma carpeta"):
        _run_evals(tiny_ckpt, tmp_path, [str(a / "test.h5"), str(b / "test.h5")])
    assert not (tmp_path / "run" / "eval").exists()  # checked before spending any inference


def test_cli_refuses_to_overwrite_another_split(tmp_path: Path, tiny_ckpt: Path):
    ds = _dataset(tmp_path / "data" / "Tiny-Sym", "valid", "test")
    out = tmp_path / "eval"
    assert _cli(tiny_ckpt, ds / "test.h5", out) == 0
    before = (out / "summary.json").read_bytes()
    with pytest.raises(FileExistsError, match="Tiny-Sym"):
        _cli(tiny_ckpt, ds / "valid.h5", out)
    assert (out / "summary.json").read_bytes() == before
    assert _cli(tiny_ckpt, ds / "test.h5", out) == 0  # same split: re-evaluation still allowed


def test_cli_grid_refuses_to_overwrite_another_split(tmp_path: Path, tiny_ckpt: Path):
    ds = _dataset(tmp_path / "data" / "Tiny-Sym", "valid", "test")
    grid = ("--postprocess-grid", "dbscan+mean,none")
    assert _cli(tiny_ckpt, ds / "test.h5", tmp_path / "g", *grid) == 0
    with pytest.raises(FileExistsError):
        _cli(tiny_ckpt, ds / "valid.h5", tmp_path / "g", *grid)


def test_valid_always_saves_predictions(tmp_path: Path, tiny_ckpt: Path):
    ds = _dataset(tmp_path / "data" / "Tiny-Sym", "valid", "test")
    _cli(tiny_ckpt, ds / "valid.h5", tmp_path / "v")
    _cli(tiny_ckpt, ds / "test.h5", tmp_path / "t")
    with np.load(tmp_path / "v" / "predictions.npz") as z, h5py.File(ds / "valid.h5") as f:
        assert sorted(z["shape_ids"].tolist()) == sorted(f)
    assert not (tmp_path / "t" / "predictions.npz").exists()  # test keeps the opt-in flag
