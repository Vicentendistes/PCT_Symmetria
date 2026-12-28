"""Schema, provenance and unique key of ``evaluations.csv`` (audit M-6)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch
import yaml

from src.metrics.evaluate import EVALUATIONS_CSV_FIELDS, append_evaluation_csv
from src.metrics.provenance import RUN_FIELDS, evaluation_key, run_completeness, training_complete
from tests.test_carril6_traceability import _eval_cli, _save_tiny_dense_ckpt, _summary, _write_eval_h5

REPO = Path(__file__).resolve().parents[1]
CENTRAL_CSV = REPO / "resultados_evaluacion" / "paper" / "evaluations.csv"


def _rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _make_run(root: Path, *, seed: int = 17, n_epochs: int = 3, max_epochs: int = 3, state: str = "interrupted") -> Path:
    """Run folder as the runner leaves it; ``state`` lies on purpose."""
    run = root / "exp" / f"seed_{seed}"
    (run / "checkpoints").mkdir(parents=True)
    ckpt = _save_tiny_dense_ckpt(run / "checkpoints" / "best.ckpt")
    payload = torch.load(ckpt, weights_only=False)
    torch.save({**payload, "epoch": 2}, ckpt)
    (run / "run_meta.json").write_text(json.dumps({"seed": seed, "init_from_checkpoint": None}), encoding="utf-8")
    (run / "status.json").write_text(json.dumps({"state": state, "max_epochs": max_epochs}), encoding="utf-8")
    (run / "config_resolved.yaml").write_text(yaml.safe_dump({"trainer": {"max_epochs": max_epochs}}), encoding="utf-8")
    (run / "metrics.csv").write_text(
        "epoch,val_loss\n" + "".join(f"{e},{1.0 - 0.1 * e}\n" for e in range(n_epochs)), encoding="utf-8"
    )
    return ckpt


def test_new_rows_carry_seed_head_epoch_complete_protocol_split(tmp_path: Path):
    ckpt = _make_run(tmp_path)
    h5 = _write_eval_h5(tmp_path / "Tiny" / "valid.h5")
    assert _eval_cli(ckpt, h5, tmp_path / "out", "--append-csv", str(tmp_path / "e.csv")) == 0
    (row,) = _rows(tmp_path / "e.csv")
    assert list(row) == EVALUATIONS_CSV_FIELDS and tuple(EVALUATIONS_CSV_FIELDS[-len(RUN_FIELDS):]) == RUN_FIELDS
    got = {k: row[k] for k in RUN_FIELDS if k != "predictions_sha256"}
    assert got == {"seed": "17", "head_type": "dense", "best_epoch": "2", "complete": "True",
                   "protocol": "paper", "split": "valid"}
    assert len(row["predictions_sha256"]) == 64
    assert _summary(tmp_path / "out")["traceability"]["predictions_sha256"] == row["predictions_sha256"]


def test_external_rescoring_inherits_the_checkpoint_sha(tmp_path: Path):
    """94 of the first 237 rows had no SHA: 3/5 degree re-scorings lost the model behind them."""
    ckpt = _make_run(tmp_path)
    h5 = _write_eval_h5(tmp_path / "Tiny" / "test.h5")
    csv_path = tmp_path / "e.csv"
    _eval_cli(ckpt, h5, tmp_path / "a", "--append-csv", str(csv_path), "--save-predictions")
    from src.metrics.evaluate import main

    npz = tmp_path / "a" / "predictions.npz"
    main(["--predictions", str(npz), "--dataset", str(h5), "--output-dir", str(tmp_path / "b"),
          "--angle-threshold", "3", "--append-csv", str(csv_path), "--quiet"])
    direct, rescored = _rows(csv_path)
    for name in ("checkpoint_sha256", "seed", "best_epoch", "head_type", "protocol", "predictions_sha256"):
        assert rescored[name] == direct[name] != "", name


def test_stale_sibling_summary_is_not_trusted(tmp_path: Path):
    ckpt = _make_run(tmp_path)
    h5 = _write_eval_h5(tmp_path / "Tiny" / "test.h5")
    _eval_cli(ckpt, h5, tmp_path / "a", "--save-predictions")
    from src.metrics.adapters import save_predictions_npz
    from src.metrics.evaluate import main

    npz = tmp_path / "a" / "predictions.npz"
    save_predictions_npz(npz, ["other"], [[]])  # replaced after the summary was written
    main(["--predictions", str(npz), "--dataset", str(h5), "--output-dir", str(tmp_path / "b"),
          "--append-csv", str(tmp_path / "e.csv"), "--quiet"])
    assert _rows(tmp_path / "e.csv")[0]["checkpoint_sha256"] == ""


# ---------------------------------------------------------------------------
# complete
# ---------------------------------------------------------------------------


def test_complete_comes_from_the_epochs_not_from_the_declared_state(tmp_path: Path):
    done = _make_run(tmp_path / "a", n_epochs=3, max_epochs=3, state="interrupted").parents[1]
    cut = _make_run(tmp_path / "b", n_epochs=2, max_epochs=3, state="finished").parents[1]
    assert run_completeness(done) is True  # E16 s13: 200/200 epochs, status "interrupted"
    assert run_completeness(cut) is False  # O06: stopped at epoch 41, never resumed
    assert run_completeness(tmp_path) is None  # no evidence -> unknown, not False


def test_complete_accepts_early_stopping():
    es = {"patience": 2, "min_delta": 0.01}
    kw = dict(max_epochs=10, early_stopping=es)
    assert training_complete([0, 1, 2], [1.0, 0.999, 0.998], **kw) is True  # gains below min_delta
    assert training_complete([0, 1, 2], [1.0, 1.1, 0.5], **kw) is False


# ---------------------------------------------------------------------------
# unique key
# ---------------------------------------------------------------------------


def _row(**kw) -> dict:
    return {"run_name": "r", "checkpoint_sha256": "a" * 64, "dataset_name": "D", "postprocess_mode": "dbscan",
            "cluster_rep": "mean", "angle_threshold_deg": 1.0, "all_count": 5, "all_mAP_standard": 0.5, **kw}


def test_duplicate_rows_are_never_silent(tmp_path: Path):
    path = tmp_path / "e.csv"
    assert append_evaluation_csv(path, _row()) == "appended"
    assert append_evaluation_csv(path, _row(run_name="renamed", angle_threshold_deg="1")) == "unchanged"
    with pytest.raises(ValueError, match="already has this evaluation"):
        append_evaluation_csv(path, _row(all_mAP_standard=0.6))
    assert [r["all_mAP_standard"] for r in _rows(path)] == ["0.5"]
    assert append_evaluation_csv(path, _row(all_mAP_standard=0.6), on_duplicate="replace") == "replaced"
    assert [r["all_mAP_standard"] for r in _rows(path)] == ["0.6"]


@pytest.mark.parametrize("change", [
    {"checkpoint_sha256": "b" * 64}, {"dataset_name": "D_valid"}, {"angle_threshold_deg": 3.0},
    {"postprocess_mode": "none"}, {"cluster_rep": "max_conf"}, {"dedup_gt_planes": True}, {"all_count": 3},
])
def test_key_separates_real_differences(change):
    assert evaluation_key(_row(**change)) != evaluation_key(_row())


def test_key_matches_a_rescoring_with_its_direct_evaluation():
    rescored = _row(postprocess_mode="external", cluster_rep="", source_postprocess_mode="dbscan", source_cluster_rep="mean")
    assert evaluation_key(rescored) == evaluation_key(_row())


# ---------------------------------------------------------------------------
# the central CSV itself
# ---------------------------------------------------------------------------


def test_central_csv_has_unique_keys_and_full_provenance():
    rows = _rows(CENTRAL_CSV)
    assert list(rows[0]) == EVALUATIONS_CSV_FIELDS
    keys = [evaluation_key(r) for r in rows]
    assert len(set(keys)) == len(keys)
    for r in rows:
        where = (r["run_name"], r["dataset_name"])
        if r["protocol"] in ("external_baseline", "external_hybrid"):
            assert len(r["predictions_sha256"]) == 64 and r["source_postprocess_mode"], where
            assert r["split"] in ("valid", "test", "full") and r["complete"] == "True", where
        else:
            assert len(r["checkpoint_sha256"]) == 64, where
            assert r["split"] in ("valid", "test", "full") and r["head_type"] and r["protocol"], where
        assert not r["dataset_name"].startswith("fold_"), where  # M-6: s13 folds had another name
    # Paper-protocol runs must state seed, epoch and that they finished
    for r in rows:
        if r["protocol"].startswith("paper"):
            assert r["seed"] and r["best_epoch"] and r["complete"] == "True", r["run_name"]
