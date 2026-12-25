"""Regression tests for the Carril-6 audit follow-ups (traceability + evaluator ergonomics).

Covers: ``--cluster-rep auto`` -> mean, single-forward post-processing grid, ``--dedup-gt-planes``,
``git_dirty`` ignoring untracked files, ``dataset_name``/cache key with parent folder, real
``gpu_name``, external rows keeping their source post-processing, ``run_meta.precision``,
``init_checkpoint_*`` propagation (run_meta / summary.json / evaluations.csv) and the
non-finite diagnostic in ``SymPointLoss``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

from scripts.run_experiment import (
    build_parser,
    dataset_cache_key,
    get_git_info as runner_get_git_info,
    prepare_local_dataset_cache,
    run_experiment,
)
from src.metrics import evaluate as evaluate_mod
from src.metrics.adapters import (
    load_external_predictions,
    load_source_postprocess,
    save_predictions_npz,
)
from src.metrics.core import dedup_gt_planes_array, evaluate_shape
from src.metrics.evaluate import (
    EVALUATIONS_CSV_FIELDS,
    append_evaluation_csv,
    get_git_info,
    infer_dataset_name,
    infer_run_name,
    main as evaluate_cli_main,
    parse_postprocess_grid,
)
from src.model.LightningSymmetryModel import LightningSymmetryModel
from src.model.losses.SymPointLoss import NonFiniteLossInputError, SymPointLoss
from src.utils.traceability import (
    INIT_CHECKPOINT_FIELDS,
    detect_gpu_name,
    inspect_init_checkpoint,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _cube() -> np.ndarray:
    coords = [-1.0, 1.0]
    return np.asarray([[x, y, z] for x in coords for y in coords for z in coords], dtype=np.float32)


def _write_eval_h5(path: Path, n: int = 5, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for i in range(n):
            g = f.create_group(f"{i:04d}-citrus-clean")
            g.create_dataset("points", data=rng.uniform(-1.0, 1.0, size=(64, 3)).astype(np.float32))
            g.create_dataset(
                "planar_symmetries",
                data=np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )
    return path


def _save_tiny_dense_ckpt(path: Path) -> Path:
    torch.manual_seed(0)
    model = LightningSymmetryModel(
        encoder_type="PointNetDense",
        head_type="dense",
        amount_of_plane_normals_predicted=4,
        hidden_dim=32,
        num_oa_layers=2,
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        path,
    )
    return path


def _eval_cli(ckpt: Path, h5: Path, out: Path, *extra: str) -> int:
    return evaluate_cli_main(
        [
            "--checkpoint", str(ckpt),
            "--dataset", str(h5),
            "--output-dir", str(out),
            "--device", "cpu",
            "--batch-size", "2",
            "--workers", "0",
            "--post-conf-threshold", "0.0",
            "--quiet",
            *extra,
        ]
    )


def _summary(path: Path) -> dict:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory) -> Path:
    return _save_tiny_dense_ckpt(tmp_path_factory.mktemp("ckpt") / "dense.ckpt")


# ---------------------------------------------------------------------------
# cluster_rep auto -> mean
# ---------------------------------------------------------------------------


def test_cluster_rep_auto_resolves_to_mean_for_dbscan_and_max_conf_stays_available(tmp_path, tiny_ckpt):
    h5 = _write_eval_h5(tmp_path / "ds" / "test.h5")

    assert _eval_cli(tiny_ckpt, h5, tmp_path / "auto", "--postprocess", "dbscan") == 0
    assert _summary(tmp_path / "auto")["postprocess_params"]["cluster_rep"] == "mean"

    # default postprocess for a dense head is dbscan: auto must still give mean
    assert _eval_cli(tiny_ckpt, h5, tmp_path / "default") == 0
    pp = _summary(tmp_path / "default")["postprocess_params"]
    assert (pp["mode"], pp["cluster_rep"]) == ("dbscan", "mean")

    # explicit max_conf is kept for historical reproducibility
    assert _eval_cli(tiny_ckpt, h5, tmp_path / "hist", "--postprocess", "dbscan", "--cluster-rep", "max_conf") == 0
    assert _summary(tmp_path / "hist")["postprocess_params"]["cluster_rep"] == "max_conf"


# ---------------------------------------------------------------------------
# post-processing grid with a single forward
# ---------------------------------------------------------------------------


def test_parse_postprocess_grid_validation():
    assert parse_postprocess_grid("dbscan+mean, dbscan+max_conf ,slot_agg_nms+mean,none") == [
        ("dbscan", "mean"),
        ("dbscan", "max_conf"),
        ("slot_agg_nms", "mean"),
        ("none", "mean"),
    ]
    assert parse_postprocess_grid("dbscan") == [("dbscan", "mean")]
    with pytest.raises(ValueError, match="Duplicate"):
        parse_postprocess_grid("dbscan+mean,dbscan+mean")
    with pytest.raises(ValueError, match="Invalid mode"):
        parse_postprocess_grid("kmeans+mean")
    with pytest.raises(ValueError, match="Invalid cluster_rep"):
        parse_postprocess_grid("dbscan+median")
    with pytest.raises(ValueError, match="at least one"):
        parse_postprocess_grid(" , ")


def test_postprocess_grid_uses_one_forward_and_matches_separate_runs(tmp_path, tiny_ckpt, monkeypatch):
    h5 = _write_eval_h5(tmp_path / "ds" / "test.h5", n=5)
    csv_path = tmp_path / "evaluations.csv"

    calls: list[int] = []
    original_forward = LightningSymmetryModel.forward

    def counting_forward(self, x):
        calls.append(int(x.shape[0]))
        return original_forward(self, x)

    monkeypatch.setattr(LightningSymmetryModel, "forward", counting_forward)

    grid = "dbscan+mean,dbscan+max_conf,slot_agg_nms+mean,none"
    rc = _eval_cli(
        tiny_ckpt, h5, tmp_path / "grid", "--postprocess-grid", grid,
        "--append-csv", str(csv_path), "--save-predictions",
    )
    assert rc == 0
    # 5 shapes, batch 2 -> 3 forwards for the WHOLE grid (not 3 x 4 variants)
    assert sum(calls) == 5 and len(calls) == 3

    labels = ["dbscan_mean", "dbscan_max_conf", "slot_agg_nms_mean", "none"]
    rows = _read_csv(csv_path)
    assert [r["postprocess_variant"] for r in rows] == labels
    assert [r["postprocess_mode"] for r in rows] == ["dbscan", "dbscan", "slot_agg_nms", "none"]
    assert [r["cluster_rep"] for r in rows][:3] == ["mean", "max_conf", "mean"]
    assert len({r["run_name"] for r in rows}) == 4  # one distinct run_name per variant

    grid_summary = json.loads((tmp_path / "grid" / "grid_summary.json").read_text(encoding="utf-8"))
    assert grid_summary["single_forward"] is True and grid_summary["variants"] == labels
    for label in labels:
        assert (tmp_path / "grid" / label / "summary.json").is_file()
        assert (tmp_path / "grid" / label / "predictions.npz").is_file()
        assert _summary(tmp_path / "grid" / label)["runtime"]["grid_single_forward"] is True

    # Each variant is identical to running that post-processing alone (separate forward)
    calls.clear()
    singles = {
        "dbscan_mean": ("--postprocess", "dbscan", "--cluster-rep", "mean"),
        "dbscan_max_conf": ("--postprocess", "dbscan", "--cluster-rep", "max_conf"),
        "slot_agg_nms_mean": ("--postprocess", "slot_agg_nms", "--cluster-rep", "mean"),
        "none": ("--postprocess", "none"),
    }
    for label, flags in singles.items():
        assert _eval_cli(tiny_ckpt, h5, tmp_path / f"single_{label}", *flags) == 0
        assert (
            _summary(tmp_path / f"single_{label}")["metrics"]
            == _summary(tmp_path / "grid" / label)["metrics"]
        ), label
    assert len(calls) == 3 * len(singles)  # separate runs pay one forward EACH


def test_postprocess_grid_rejects_conflicting_flags_and_non_dense(tmp_path, tiny_ckpt):
    h5 = _write_eval_h5(tmp_path / "ds" / "test.h5", n=2)
    with pytest.raises(ValueError, match="do not combine"):
        _eval_cli(tiny_ckpt, h5, tmp_path / "o", "--postprocess-grid", "dbscan+mean", "--postprocess", "dbscan")

    preds = tmp_path / "p.npz"
    save_predictions_npz(preds, ["0000-citrus-clean"], [np.zeros((0, 7), dtype=np.float32)])
    with pytest.raises(ValueError, match="dense checkpoints"):
        evaluate_cli_main(
            ["--model-type", "external", "--predictions", str(preds), "--dataset", str(h5),
             "--output-dir", str(tmp_path / "o2"), "--postprocess-grid", "dbscan+mean", "--quiet"]
        )


# ---------------------------------------------------------------------------
# GT deduplication
# ---------------------------------------------------------------------------


def test_dedup_gt_planes_array_merges_only_same_angle_and_offset():
    diag = float(np.linalg.norm(np.ptp(_cube(), axis=0)))  # sqrt(12)
    gts = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # exact duplicate -> removed
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # antipodal normal, same plane -> removed
            [math.cos(math.radians(0.3)), math.sin(math.radians(0.3)), 0.0, 0.0, 0.0, 0.0],  # 0.3 deg -> removed
            [math.cos(math.radians(3.0)), math.sin(math.radians(3.0)), 0.0, 0.0, 0.0, 0.0],  # 3 deg -> kept
            [1.0, 0.0, 0.0, 0.5, 0.0, 0.0],  # same normal, offset 0.5 >> 0.01*diag -> kept
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # different plane -> kept
        ]
    )
    kept, removed = dedup_gt_planes_array(gts, diag)
    assert removed == 3
    assert kept.shape == (4, 6)
    np.testing.assert_allclose(kept[0], gts[0])  # order-stable: first of each group survives

    # Fewer than two planes / NaN rows are untouched
    one, n0 = dedup_gt_planes_array(gts[:1], diag)
    assert n0 == 0 and one.shape == (1, 6)
    nan_gt = np.array([[np.nan, 0, 0, 0, 0, 0], [np.nan, 0, 0, 0, 0, 0]])
    assert dedup_gt_planes_array(nan_gt, diag)[1] == 0


def test_evaluate_shape_dedup_is_opt_in_and_removes_guaranteed_fn():
    pts = _cube()
    gt = np.array([[1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=np.float32)  # duplicated GT plane
    pred = np.array([[1, 0, 0, 0, 0, 0, 0.99]], dtype=np.float32)

    legacy = evaluate_shape(pts, pred, gt, eval_conf_threshold=0.9)
    assert (legacy.k_gt, legacy.tp, legacy.fn, legacy.gt_dedup_removed) == (2, 1, 1, 0)

    explicit_off = evaluate_shape(pts, pred, gt, eval_conf_threshold=0.9, dedup_gt_planes=False)
    assert explicit_off == legacy  # default/False is bit-identical to legacy

    deduped = evaluate_shape(pts, pred, gt, eval_conf_threshold=0.9, dedup_gt_planes=True)
    assert (deduped.k_gt, deduped.tp, deduped.fn, deduped.gt_dedup_removed) == (1, 1, 0, 1)
    assert deduped.exact_match and not legacy.exact_match


def test_dedup_flag_reaches_summary_and_csv(tmp_path, tiny_ckpt):
    h5 = tmp_path / "ds" / "test.h5"
    h5.parent.mkdir(parents=True)
    rng = np.random.default_rng(3)
    with h5py.File(h5, "w") as f:
        for i in range(3):
            g = f.create_group(f"{i:04d}-citrus-clean")
            g.create_dataset("points", data=rng.uniform(-1, 1, size=(64, 3)).astype(np.float32))
            g.create_dataset(
                "planar_symmetries",
                data=np.array([[1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=np.float32),
            )
    csv_path = tmp_path / "e.csv"
    assert _eval_cli(tiny_ckpt, h5, tmp_path / "off", "--append-csv", str(csv_path)) == 0
    assert _eval_cli(tiny_ckpt, h5, tmp_path / "on", "--append-csv", str(csv_path), "--dedup-gt-planes") == 0

    off, on = _summary(tmp_path / "off"), _summary(tmp_path / "on")
    assert off["eval_params"]["dedup_gt_planes"] is False
    assert off["gt_dedup"] == {"enabled": False, "planes_removed": 0, "shapes_affected": 0}
    assert on["eval_params"]["dedup_gt_planes"] is True
    assert on["gt_dedup"] == {"enabled": True, "planes_removed": 3, "shapes_affected": 3}

    row_off, row_on = _read_csv(csv_path)
    assert (row_off["dedup_gt_planes"], row_off["gt_dedup_removed"]) == ("False", "0")
    assert (row_on["dedup_gt_planes"], row_on["gt_dedup_removed"]) == ("True", "3")


# ---------------------------------------------------------------------------
# git_dirty ignores untracked files
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo, check=True, capture_output=True,
    )


def test_git_dirty_ignores_untracked_but_flags_tracked_changes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "code.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "code.py")
    _git(repo, "commit", "-q", "-m", "init")

    commit, dirty = get_git_info(repo)
    assert commit and dirty is False
    assert runner_get_git_info(repo)[1] is False

    (repo / "notebook.ipynb").write_text("{}", encoding="utf-8")  # untracked
    (repo / "shot.png").write_bytes(b"png")  # untracked
    assert get_git_info(repo)[1] is False
    assert runner_get_git_info(repo)[1] is False

    (repo / "code.py").write_text("x = 2\n", encoding="utf-8")  # tracked modification
    assert get_git_info(repo)[1] is True
    assert runner_get_git_info(repo)[1] is True


def test_git_info_outside_a_repo_is_none(tmp_path):
    assert get_git_info(tmp_path) == (None, None)


# ---------------------------------------------------------------------------
# dataset_name / cache key with parent folder
# ---------------------------------------------------------------------------


def test_dataset_name_includes_parent_for_generic_fold_folders(tmp_path):
    root = tmp_path / "ShapeNet_Symmetry_850-folds"
    names = {}
    for k in range(3):
        p = root / f"fold_{k}" / "test.h5"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"")
        names[k] = infer_dataset_name(p)
    assert names[0] == "ShapeNet_Symmetry_850-folds/fold_0"
    assert len(set(names.values())) == 3  # no fold collides

    valid = root / "fold_0" / "valid.h5"
    valid.write_bytes(b"")
    assert infer_dataset_name(valid) == "ShapeNet_Symmetry_850-folds/fold_0_valid"

    # Descriptive folders keep their historical name
    plain = tmp_path / "Symmetria-Hard-100k-preproc" / "test.h5"
    plain.parent.mkdir()
    plain.write_bytes(b"")
    assert infer_dataset_name(plain) == "Symmetria-Hard-100k-preproc"

    # run names stay filesystem-friendly
    assert "/" not in infer_run_name("dense", None, None, names[0])


def test_summary_and_csv_carry_parent_dataset_name(tmp_path, tiny_ckpt):
    h5 = _write_eval_h5(tmp_path / "ShapeNet_Symmetry_850-folds" / "fold_1" / "test.h5", n=2)
    csv_path = tmp_path / "e.csv"
    assert _eval_cli(tiny_ckpt, h5, tmp_path / "o", "--append-csv", str(csv_path)) == 0
    assert _summary(tmp_path / "o")["traceability"]["dataset_name"] == "ShapeNet_Symmetry_850-folds/fold_1"
    assert _read_csv(csv_path)[0]["dataset_name"] == "ShapeNet_Symmetry_850-folds/fold_1"


def test_cache_key_keeps_folds_apart(tmp_path):
    folds = tmp_path / "ShapeNet_Symmetry_850-folds"
    other = tmp_path / "Other-folds"
    for d in (folds / "fold_0", folds / "fold_1", other / "fold_0"):
        d.mkdir(parents=True)
    keys = {
        dataset_cache_key(str(folds / "fold_0")),
        dataset_cache_key(str(folds / "fold_1")),
        dataset_cache_key(str(other / "fold_0")),
    }
    assert keys == {
        "ShapeNet_Symmetry_850-folds/fold_0",
        "ShapeNet_Symmetry_850-folds/fold_1",
        "Other-folds/fold_0",
    }
    # Descriptive names and non-local names are unchanged (existing caches stay valid)
    (tmp_path / "Symmetria-Hard-100k-preproc").mkdir()
    assert dataset_cache_key(str(tmp_path / "Symmetria-Hard-100k-preproc")) == "Symmetria-Hard-100k-preproc"
    assert dataset_cache_key("ShapeNet_Symmetry_850-folds/fold_2/") == "ShapeNet_Symmetry_850-folds/fold_2"


def test_prepare_cache_does_not_collide_between_folds(tmp_path):
    data_root, cache_root = tmp_path / "data", tmp_path / "cache"
    for k in range(2):
        d = data_root / "ShapeNet-folds" / f"fold_{k}"
        d.mkdir(parents=True)
        (d / "test.h5").write_bytes(f"fold-{k}".encode())
    dirs = [
        prepare_local_dataset_cache(f"ShapeNet-folds/fold_{k}", cache_root=cache_root, data_root=data_root)[0]
        for k in range(2)
    ]
    assert dirs[0] != dirs[1]
    assert (dirs[0] / "test.h5").read_bytes() == b"fold-0"
    assert (dirs[1] / "test.h5").read_bytes() == b"fold-1"


# ---------------------------------------------------------------------------
# gpu_name
# ---------------------------------------------------------------------------


def test_detect_gpu_name_falls_back_to_nvidia_smi(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        "src.utils.traceability.subprocess.check_output",
        lambda *a, **k: "NVIDIA A100-SXM4-40GB\n",
    )
    assert detect_gpu_name() == "NVIDIA A100-SXM4-40GB"

    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("src.utils.traceability.subprocess.check_output", boom)
    assert detect_gpu_name() is None  # never raises


def test_summary_gpu_name_is_filled_when_adapter_reports_none(monkeypatch):
    monkeypatch.setattr(evaluate_mod, "detect_gpu_name", lambda *a, **k: "Tesla T4")
    from src.metrics.adapters import AdapterRunResult
    from src.metrics.core import aggregate_results

    res = AdapterRunResult(records=[], model_type="dense", device="cuda:0", gpu_name=None)
    summary = evaluate_mod.build_summary_payload(
        run_name="r", adapter_result=res, metrics=aggregate_results([]),
        dataset_path=Path("x/test.h5"), checkpoint_path=None, checkpoint_sha256=None,
        predictions_path=None, eval_params={"angle_threshold_deg": 1.0}, postprocess_params={"mode": "none"},
        runtime_config={}, git_commit=None, git_dirty=None, timestamp_utc="t",
    )
    assert summary["runtime"]["gpu_name"] == "Tesla T4"

    cpu = AdapterRunResult(records=[], model_type="dense", device="cpu", gpu_name=None)
    summary_cpu = evaluate_mod.build_summary_payload(
        run_name="r", adapter_result=cpu, metrics=aggregate_results([]),
        dataset_path=Path("x/test.h5"), checkpoint_path=None, checkpoint_sha256=None,
        predictions_path=None, eval_params={"angle_threshold_deg": 1.0}, postprocess_params={"mode": "none"},
        runtime_config={}, git_commit=None, git_dirty=None, timestamp_utc="t",
    )
    assert summary_cpu["runtime"]["gpu_name"] is None


def _run_until_model_build(monkeypatch, args) -> None:
    """Real launch stopped right before training: run_meta.json/config_resolved.yaml are written."""
    import src.model.LightningSymmetryModel as model_module

    def stop(**_kwargs):
        raise RuntimeError("stop-before-training")

    monkeypatch.setattr(model_module, "LightningSymmetryModel", stop)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # also restores the value the runner may set
    assert run_experiment(args) == 1
    status = json.loads((Path(args.run_dir) / "status.json").read_text(encoding="utf-8"))
    assert "stop-before-training" in status["last_error"]


def test_runner_reports_real_gpu_when_preflight_is_skipped(tmp_path, monkeypatch):
    import scripts.run_experiment as rx

    ds_dir = _tiny_train_dataset(tmp_path / "data_src" / "Tiny-Sym")
    cfg_path = _write_tiny_config(tmp_path / "tiny.yaml", ds_dir)
    monkeypatch.setattr(rx, "detect_gpu_name", lambda *a, **k: "NVIDIA A100-SXM4-40GB")
    run_dir = tmp_path / "runs" / "g" / "seed_1"
    args = build_parser().parse_args(
        ["--exp-id", "g", "--seed", "1", "--config", str(cfg_path), "--gpu", "0", "--skip-preflight",
         "--dataset", "Tiny-Sym", "--data-root", str(tmp_path / "data_src"), "--cache-dir", str(tmp_path / "cache"),
         "--run-dir", str(run_dir), "--min-free-gb", "0.01", "--skip-hub-sync"]
    )
    _run_until_model_build(monkeypatch, args)
    assert json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))["gpu_name"] == "NVIDIA A100-SXM4-40GB"

    # A genuine CPU run keeps "cpu"
    run_dir2 = tmp_path / "runs" / "g" / "seed_2"
    args2 = build_parser().parse_args(
        ["--exp-id", "g", "--seed", "2", "--config", str(cfg_path), "--gpu", "-1", "--accelerator", "cpu",
         "--dataset", "Tiny-Sym", "--data-root", str(tmp_path / "data_src"), "--cache-dir", str(tmp_path / "cache"),
         "--run-dir", str(run_dir2), "--min-free-gb", "0.01", "--skip-hub-sync"]
    )
    _run_until_model_build(monkeypatch, args2)
    assert json.loads((run_dir2 / "run_meta.json").read_text(encoding="utf-8"))["gpu_name"] == "cpu"


# ---------------------------------------------------------------------------
# external rows keep the post-processing of origin
# ---------------------------------------------------------------------------


def test_external_rows_keep_source_postprocess_from_npz_and_from_sibling_summary(tmp_path, tiny_ckpt):
    h5 = _write_eval_h5(tmp_path / "ds" / "test.h5", n=3)
    src_csv, ext_csv = tmp_path / "src.csv", tmp_path / "ext.csv"

    # 1) A dense run saves predictions.npz (now with postprocess_json) + sibling summary.json
    assert _eval_cli(
        tiny_ckpt, h5, tmp_path / "src", "--postprocess", "dbscan", "--cluster-rep", "max_conf",
        "--dbscan-eps", "0.02", "--dbscan-min-samples", "3", "--save-predictions", "--append-csv", str(src_csv),
    ) == 0
    preds = tmp_path / "src" / "predictions.npz"
    meta = load_source_postprocess(preds)
    assert meta["mode"] == "dbscan" and meta["cluster_rep"] == "max_conf" and meta["origin"] == "npz"
    assert load_external_predictions(preds)  # extra npz key stays backward compatible

    def rescore(predictions: Path, out: Path) -> dict:
        evaluate_cli_main(
            ["--model-type", "external", "--predictions", str(predictions), "--dataset", str(h5),
             "--output-dir", str(out), "--append-csv", str(ext_csv), "--quiet"]
        )
        return _read_csv(ext_csv)[-1]

    row = rescore(preds, tmp_path / "ext1")
    assert row["model_type"] == "external" and row["postprocess_mode"] == "external"
    assert row["source_postprocess_mode"] == "dbscan"
    assert row["source_cluster_rep"] == "max_conf"
    assert float(row["source_dbscan_eps"]) == pytest.approx(0.02)
    assert row["source_dbscan_min_samples"] == "3"
    assert row["source_postprocess_origin"] == "npz"
    assert _summary(tmp_path / "ext1")["postprocess_params"]["source"]["cluster_rep"] == "max_conf"

    # 2) Legacy predictions.npz WITHOUT metadata: recovered from the sibling summary.json
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    saved = load_external_predictions(preds)
    save_predictions_npz(legacy_dir / "predictions.npz", list(saved), list(saved.values()))
    (legacy_dir / "summary.json").write_text(
        (tmp_path / "src" / "summary.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    row2 = rescore(legacy_dir / "predictions.npz", tmp_path / "ext2")
    assert row2["source_postprocess_mode"] == "dbscan"
    assert row2["source_cluster_rep"] == "max_conf"
    assert row2["source_postprocess_origin"] == "summary.json"

    # 3) Nothing recorded anywhere -> blank, not invented
    bare = tmp_path / "bare"
    bare.mkdir()
    save_predictions_npz(bare / "predictions.npz", list(saved), list(saved.values()))
    assert load_source_postprocess(bare / "predictions.npz") is None
    row3 = rescore(bare / "predictions.npz", tmp_path / "ext3")
    assert row3["source_postprocess_mode"] == "" and row3["source_cluster_rep"] == ""

    # 4) A sibling summary.json that is itself an external re-scoring: its recorded source is used
    chain = tmp_path / "chain"
    chain.mkdir()
    save_predictions_npz(chain / "predictions.npz", list(saved), list(saved.values()))
    (chain / "summary.json").write_text(
        (tmp_path / "ext1" / "summary.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    chained = load_source_postprocess(chain / "predictions.npz")
    assert chained["mode"] == "dbscan" and chained["cluster_rep"] == "max_conf"


# ---------------------------------------------------------------------------
# CSV schema compatibility
# ---------------------------------------------------------------------------


def test_legacy_csv_header_is_upgraded_in_place_without_losing_rows(tmp_path):
    n_legacy = EVALUATIONS_CSV_FIELDS.index("summary_json_path") + 1
    legacy_fields = EVALUATIONS_CSV_FIELDS[:n_legacy]
    path = tmp_path / "evaluations.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=legacy_fields)
        w.writeheader()
        w.writerow({"run_name": "old_run", "model_type": "dense", "all_count": 10})

    append_evaluation_csv(path, {"run_name": "new_run", "model_type": "dense", "postprocess_variant": "dbscan_mean"})

    rows = _read_csv(path)
    assert [r["run_name"] for r in rows] == ["old_run", "new_run"]
    assert rows[0]["all_count"] == "10" and rows[0]["postprocess_variant"] == ""
    assert rows[1]["postprocess_variant"] == "dbscan_mean"
    assert list(rows[0].keys()) == EVALUATIONS_CSV_FIELDS

    # Unknown schema is still rejected
    bad = tmp_path / "bad.csv"
    bad.write_text("run_name,something_else\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV schema mismatch"):
        append_evaluation_csv(bad, {"run_name": "x"})


# ---------------------------------------------------------------------------
# runner: precision + init_checkpoint_* (run_meta / summary.json / evaluations.csv)
# ---------------------------------------------------------------------------


def _tiny_train_dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for split, count in (("train.h5", 4), ("valid.h5", 2), ("test.h5", 2)):
        with h5py.File(root / split, "w") as f:
            for i in range(count):
                half = rng.uniform(-0.5, 0.5, size=(32, 3)).astype(np.float32)
                mirrored = half.copy()
                mirrored[:, 0] = -mirrored[:, 0]
                g = f.create_group(f"shape_{i:03d}")
                g.create_dataset("points", data=np.concatenate([half, mirrored], axis=0))
                g.create_dataset(
                    "planar_symmetries",
                    data=np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                )
                g.attrs["category"] = "box"
                g.attrs["perturbation"] = "none"
    return root


def _write_tiny_config(path: Path, dataset_dir: Path, precision: str = "32-true") -> Path:
    cfg = {
        "seed_everything": 13,
        "trainer": {"accelerator": "cpu", "devices": 1, "precision": precision, "max_epochs": 1},
        "model": {
            "encoder_type": "PointNetDense", "head_type": "dense", "learning_rate": 1e-3,
            "weight_decay": 1e-4, "amount_of_plane_normals_predicted": 4, "w_conf": 1.0, "w_vec": 1.0,
            "w_cent": 1.0, "w_rsd": 0.1, "input_channels": 3, "hidden_dim": 32,
            "use_conf_logits": True, "fused_optimizer": False,
        },
        "data": {
            "dataset_path": str(dataset_dir), "batch_size": 2, "n_workers": 0,
            "persistent_workers": False, "pin_memory": False, "shuffle": True,
            "transform": {"class_path": "src.dataset.transforms.IdentityTransform.IdentityTransform"},
            "val_transform": {"class_path": "src.dataset.transforms.IdentityTransform.IdentityTransform"},
        },
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _runner_args(tmp_path: Path, cfg: Path, exp: str, run_dir: Path, *extra: str):
    return build_parser().parse_args(
        ["--exp-id", exp, "--seed", "13", "--config", str(cfg), "--gpu", "-1", "--accelerator", "cpu",
         "--dataset", "Tiny-Sym", "--data-root", str(tmp_path / "data_src"), "--cache-dir", str(tmp_path / "cache"),
         "--run-dir", str(run_dir), "--min-free-gb", "0.01", "--max-epochs", "1", "--skip-hub-sync", *extra]
    )


def test_run_meta_precision_is_filled_from_resolved_config_and_cli_override(tmp_path, monkeypatch):
    ds_dir = _tiny_train_dataset(tmp_path / "data_src" / "Tiny-Sym")
    cfg = _write_tiny_config(tmp_path / "tiny.yaml", ds_dir, precision="16-mixed")

    run_cfg = tmp_path / "runs" / "p_cfg"
    _run_until_model_build(monkeypatch, _runner_args(tmp_path, cfg, "p_cfg", run_cfg))
    assert json.loads((run_cfg / "run_meta.json").read_text(encoding="utf-8"))["precision"] == "16-mixed"

    run_cli = tmp_path / "runs" / "p_cli"
    _run_until_model_build(monkeypatch, _runner_args(tmp_path, cfg, "p_cli", run_cli, "--precision", "bf16-mixed"))
    assert json.loads((run_cli / "run_meta.json").read_text(encoding="utf-8"))["precision"] == "bf16-mixed"
    resolved = yaml.safe_load((run_cli / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert resolved["trainer"]["precision"] == "bf16-mixed"  # run_meta agrees with what really ran


def test_init_checkpoint_fields_propagate_to_run_meta_summary_and_csv(tmp_path):
    ds_dir = _tiny_train_dataset(tmp_path / "data_src" / "Tiny-Sym")
    cfg = _write_tiny_config(tmp_path / "tiny.yaml", ds_dir)

    # Base run: no init checkpoint -> fields stay empty everywhere
    base_dir = tmp_path / "runs" / "base" / "seed_13"
    assert run_experiment(_runner_args(tmp_path, cfg, "base", base_dir, "--max-epochs", "2")) == 0
    base_meta = json.loads((base_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert base_meta["precision"] == "32-true"
    assert all(base_meta[k] is None for k in INIT_CHECKPOINT_FIELDS)
    base_row = _read_csv(base_dir / "evaluations.csv")[0]
    assert all(base_row[k] == "" for k in INIT_CHECKPOINT_FIELDS)
    assert _summary(base_dir / "eval" / "Tiny-Sym")["traceability"]["init_checkpoint"] is None

    # Fine-tuning run initialised from the base checkpoint
    base_ckpt = base_dir / "checkpoints" / "best.ckpt"
    expected_sha = hashlib.sha256(base_ckpt.read_bytes()).hexdigest()
    payload = torch.load(base_ckpt, map_location="cpu", weights_only=False)

    ft_dir = tmp_path / "runs" / "ft" / "seed_13"
    ft_args = _runner_args(
        tmp_path, cfg, "ft", ft_dir,
        "--init-from-checkpoint", str(base_ckpt),
        "--init-source-run", "E20-tesis/version_1",
        "--init-source-protocol", "tesis: 32-true, cent_mode origin",
    )
    assert run_experiment(ft_args) == 0

    meta = json.loads((ft_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["init_checkpoint_sha256"] == expected_sha
    assert meta["init_checkpoint_epoch"] == int(payload["epoch"])
    assert meta["init_checkpoint_global_step"] == int(payload["global_step"])
    assert meta["init_checkpoint_val_loss"] == pytest.approx(float(payload["callbacks"][
        next(k for k in payload["callbacks"] if k.startswith("ModelCheckpoint"))
    ]["current_score"]))
    assert meta["init_checkpoint_source_run"] == "E20-tesis/version_1"
    assert meta["init_checkpoint_source_protocol"] == "tesis: 32-true, cent_mode origin"

    summary = _summary(ft_dir / "eval" / "Tiny-Sym")
    for key in INIT_CHECKPOINT_FIELDS:
        assert summary["traceability"]["init_checkpoint"][key] == meta[key]

    row = _read_csv(ft_dir / "evaluations.csv")[0]
    assert row["init_checkpoint_sha256"] == expected_sha
    assert row["init_checkpoint_epoch"] == str(meta["init_checkpoint_epoch"])
    assert row["init_checkpoint_global_step"] == str(meta["init_checkpoint_global_step"])
    assert float(row["init_checkpoint_val_loss"]) == pytest.approx(meta["init_checkpoint_val_loss"])
    assert row["init_checkpoint_source_run"] == "E20-tesis/version_1"
    assert row["init_checkpoint_source_protocol"] == "tesis: 32-true, cent_mode origin"
    assert row["dataset_name"]  # CSV schema is a superset of the legacy columns
    assert list(row.keys()) == EVALUATIONS_CSV_FIELDS


def test_inspect_init_checkpoint_derives_source_from_neighbouring_run_meta(tmp_path):
    run_dir = tmp_path / "runs" / "src_exp" / "seed_7"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt = _save_tiny_dense_ckpt(ckpt_dir / "best.ckpt")
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw.update({"epoch": 198, "global_step": 217706})
    raw["callbacks"] = {"ModelCheckpoint{'monitor': 'val_loss'}": {"current_score": torch.tensor(0.005425)}}
    torch.save(raw, ckpt)
    (run_dir / "run_meta.json").write_text(json.dumps({"run_id": "src_exp/seed_7"}), encoding="utf-8")

    info = inspect_init_checkpoint(ckpt)
    assert tuple(info) == INIT_CHECKPOINT_FIELDS
    assert info["init_checkpoint_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert info["init_checkpoint_epoch"] == 198
    assert info["init_checkpoint_global_step"] == 217706
    assert info["init_checkpoint_val_loss"] == pytest.approx(0.005425)
    assert info["init_checkpoint_source_run"] == "src_exp/seed_7"
    assert "head_type=dense" in info["init_checkpoint_source_protocol"]


def test_init_checkpoint_json_flag_is_recorded_by_the_evaluator(tmp_path, tiny_ckpt):
    h5 = _write_eval_h5(tmp_path / "ds" / "test.h5", n=2)
    info = {k: None for k in INIT_CHECKPOINT_FIELDS}
    info.update(init_checkpoint_sha256="728e9af3", init_checkpoint_epoch=198, init_checkpoint_val_loss=0.005425)
    csv_path = tmp_path / "e.csv"
    assert _eval_cli(tiny_ckpt, h5, tmp_path / "o", "--append-csv", str(csv_path),
                     "--init-checkpoint-json", json.dumps(info)) == 0
    row = _read_csv(csv_path)[0]
    assert row["init_checkpoint_sha256"] == "728e9af3" and row["init_checkpoint_epoch"] == "198"

    info_file = tmp_path / "init.json"
    info_file.write_text(json.dumps(info), encoding="utf-8")
    assert _eval_cli(tiny_ckpt, h5, tmp_path / "o2", "--init-checkpoint-json", str(info_file)) == 0
    assert _summary(tmp_path / "o2")["traceability"]["init_checkpoint"]["init_checkpoint_epoch"] == 198


# ---------------------------------------------------------------------------
# SymPointLoss: non-finite diagnostic before the Hungarian matching
# ---------------------------------------------------------------------------


def _loss_inputs(B: int = 3, N: int = 6, M: int = 4):
    g = torch.Generator().manual_seed(0)
    pts = torch.randn(B, N, 3, generator=g)
    pn = torch.randn(B, N, M, 3, generator=g)
    pc = torch.rand(B, N, M, generator=g)
    pcent = torch.randn(B, N, 3, generator=g)
    gt = torch.zeros(B, 2, 6)
    gt[..., 0] = 1.0
    mask = torch.tensor([[True, False]] * B)
    return pts, pn, pc, pcent, gt, mask


def test_sympointloss_reports_which_tensor_and_batch_rows_are_non_finite():
    pts, pn, pc, pcent, gt, mask = _loss_inputs()
    pn[1, 2, 0, 1] = float("nan")
    pn[2, 0, 1, 0] = float("inf")
    loss_fn = SymPointLoss()

    with pytest.raises(NonFiniteLossInputError) as exc_info:
        loss_fn(
            pts, pn, pc, pcent, gt_padded=gt, gt_mask=mask,
            diagnostic_context=lambda: {
                "shape_ids": ["a-0", "b-1", "c-2"], "grad_scaler_scale": 32768.0, "global_step": 123,
            },
        )
    err = exc_info.value
    assert isinstance(err, ValueError)  # same exception family as before (scipy raised ValueError)
    msg = str(err)
    assert "pred_normals" in msg and "1 NaN" in msg and "1 Inf" in msg
    assert "batch rows [1, 2]" in msg
    assert "['b-1', 'c-2']" in msg  # affected shape ids
    assert "grad_scaler_scale=32768.0" in msg and "global_step=123" in msg

    rep = err.report
    assert set(rep["tensors"]) >= {"pred_normals", "cost_matrix"}  # pn poisons the cost matrix
    assert "pred_confs" not in rep["tensors"] and "points" not in rep["tensors"]  # clean tensors not blamed
    assert rep["tensors"]["pred_normals"]["batch_indices"] == [1, 2]
    assert rep["affected_batch_indices"] == [1, 2]
    assert rep["affected_shape_ids"] == ["b-1", "c-2"]
    assert rep["context"]["grad_scaler_scale"] == 32768.0


def test_sympointloss_blames_pred_centers_and_works_without_context():
    pts, pn, pc, pcent, gt, mask = _loss_inputs()
    pcent[0, 3, 2] = float("nan")
    with pytest.raises(NonFiniteLossInputError) as exc_info:
        SymPointLoss()(pts, pn, pc, pcent, gt_padded=gt, gt_mask=mask)
    assert "pred_centers" in str(exc_info.value)
    assert exc_info.value.report["affected_shape_ids"] is None
    assert exc_info.value.report["tensors"]["pred_centers"]["batch_indices"] == [0]


def test_sympointloss_bad_context_callable_never_masks_the_real_error():
    pts, pn, pc, pcent, gt, mask = _loss_inputs()
    pn[0, 0, 0, 0] = float("nan")

    def broken():
        raise RuntimeError("trainer not attached")

    with pytest.raises(NonFiniteLossInputError, match="pred_normals") as exc_info:
        SymPointLoss()(pts, pn, pc, pcent, gt_padded=gt, gt_mask=mask, diagnostic_context=broken)
    assert "diagnostic_context_error" in exc_info.value.report["context"]


def test_sympointloss_finite_inputs_are_unchanged_by_the_check():
    pts, pn, pc, pcent, gt, mask = _loss_inputs()
    base = SymPointLoss()(pts, pn, pc, pcent, gt_padded=gt, gt_mask=mask)
    with_ctx = SymPointLoss()(
        pts, pn, pc, pcent, gt_padded=gt, gt_mask=mask, diagnostic_context={"shape_ids": ["x"] * 3}
    )
    assert torch.isfinite(base) and torch.equal(base, with_ctx)


def test_lightning_step_passes_shape_ids_and_scaler_scale_to_the_loss():
    model = LightningSymmetryModel(
        encoder_type="PointNetDense", head_type="dense",
        amount_of_plane_normals_predicted=4, hidden_dim=32, num_oa_layers=2,
    )
    model.eval()
    B, N, M = 2, 8, 4
    batch = {
        "points": torch.randn(B, N, 3),
        "planar_symmetries": torch.tensor([[[1.0, 0, 0, 0, 0, 0]]] * B),
        "planar_mask": torch.ones(B, 1, dtype=torch.bool),
        "shape_ids": ["0001-citrus-clean", "0002-citrus-clean"],
    }
    nan_normals = torch.randn(B, N, M, 3)
    nan_normals[1] = float("nan")
    model._run_net = lambda x: (nan_normals, torch.rand(B, N, M), torch.zeros(B, N, 3))  # type: ignore[method-assign]

    class _Scaler:
        @staticmethod
        def get_scale() -> float:
            return 65536.0

    class _Plugin:
        scaler = _Scaler()

    class _Trainer:
        precision_plugin = _Plugin()

    model._trainer = _Trainer()  # what Lightning attaches during fit
    with pytest.raises(NonFiniteLossInputError) as exc_info:
        model._step(batch, "train")
    msg = str(exc_info.value)
    assert "['0002-citrus-clean']" in msg
    assert "grad_scaler_scale=65536.0" in msg
    assert "step_tag=train" in msg


# ---------------------------------------------------------------------------
# Review fixes (Carril 6): thesis-style init checkpoints and local fold folders
# ---------------------------------------------------------------------------


def test_inspect_init_checkpoint_protocol_for_thesis_style_hparams(tmp_path):
    """Thesis checkpoints lack cent_mode/head_type: the protocol must still be described."""
    run_dir = tmp_path / "runs" / "thesis" / "version_1"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt = _save_tiny_dense_ckpt(ckpt_dir / "best.ckpt")
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    hp = dict(raw["hyper_parameters"])
    for key in ("cent_mode", "head_type"):
        hp.pop(key, None)
    hp["use_conf_logits"] = False
    raw["hyper_parameters"] = hp
    torch.save(raw, ckpt)

    protocol = inspect_init_checkpoint(ckpt)["init_checkpoint_source_protocol"]
    assert protocol is not None
    assert "use_conf_logits=False" in protocol
    assert "cent_mode=origin (default; absent in ckpt)" in protocol
    assert "head_type=dense (default; absent in ckpt)" in protocol
    assert "conf_from_logits" not in protocol

    # A paper run directory also exposes its precision through config_resolved.yaml
    (run_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump({"trainer": {"precision": "16-mixed"}}), encoding="utf-8"
    )
    assert "precision=16-mixed" in inspect_init_checkpoint(ckpt)["init_checkpoint_source_protocol"]


def test_run_meta_dataset_name_disambiguates_local_fold_folders(tmp_path, monkeypatch):
    """Local fold folders bypass the cache but run_meta must still say which dataset."""
    fold_dir = _tiny_train_dataset(tmp_path / "local" / "ShapeNet_Symmetry_850-folds" / "fold_1")
    cfg = _write_tiny_config(tmp_path / "tiny.yaml", fold_dir)
    run_dir = tmp_path / "runs" / "fold"
    args = build_parser().parse_args(
        ["--exp-id", "fold", "--seed", "13", "--config", str(cfg), "--gpu", "-1", "--accelerator", "cpu",
         "--dataset", str(fold_dir), "--data-root", str(tmp_path / "data_src"), "--cache-dir", str(tmp_path / "cache"),
         "--run-dir", str(run_dir), "--min-free-gb", "0.01", "--skip-hub-sync"]
    )
    _run_until_model_build(monkeypatch, args)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["dataset_name"] == "ShapeNet_Symmetry_850-folds/fold_1"
