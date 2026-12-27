"""Unit and end-to-end CPU tests for the leak-free geometric/hybrid and FAST baseline runners."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

from scripts import eval_fast_baseline as fast_cli
from scripts import eval_geometric_baseline as geom_cli
from src.metrics.evaluate import main as eval_main


def _symmetric_box_points(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned anisotropic box with 3 exact orthogonal reflection planes (x=0, y=0, z=0)."""
    rng = np.random.default_rng(seed)
    # 128 base points in positive octant, mirrored across all 8 octants -> 1024 exact symmetric points
    base = rng.uniform(0.05, 1.0, size=(128, 3)) * np.array([1.0, 0.7, 0.45])
    octants = [base * np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    pts = np.concatenate(octants, axis=0).astype(np.float32)
    gt = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    return pts, gt


def _write_h5(path: Path, shapes: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as fh:
        for sid, (pts, gt) in shapes.items():
            g = fh.create_group(sid)
            g.create_dataset("points", data=pts)
            g.create_dataset("planar_symmetries", data=gt)
    return path


def test_geometric_baseline_recovers_exact_planes_and_evaluates_with_official_cli(tmp_path: Path):
    valid_h5 = _write_h5(
        tmp_path / "Sym" / "valid.h5",
        {"000001-citrus-clean": _symmetric_box_points(1), "000002-citrus-clean": _symmetric_box_points(2)},
    )
    test_h5 = _write_h5(
        tmp_path / "Sym" / "test.h5",
        {"000010-citrus-clean": _symmetric_box_points(10), "000011-citrus-clean": _symmetric_box_points(11)},
    )

    assert geom_cli.main(["propose", "--dataset", str(valid_h5), "--output-dir", str(tmp_path / "g_val"), "--workers", "1"]) == 0
    assert geom_cli.main(["propose", "--dataset", str(test_h5), "--output-dir", str(tmp_path / "g_tst"), "--workers", "1"]) == 0

    frozen = tmp_path / "frozen_geom.json"
    assert (
        geom_cli.main(
            [
                "calibrate",
                "--dataset",
                str(valid_h5),
                "--geom-candidates",
                str(tmp_path / "g_val" / "raw_candidates.npz"),
                "--output-json",
                str(frozen),
            ]
        )
        == 0
    )
    pred_npz = tmp_path / "g_tst_applied" / "predictions.npz"
    assert (
        geom_cli.main(
            [
                "apply",
                "--frozen-json",
                str(frozen),
                "--operating-point",
                "best_map",
                "--geom-candidates",
                str(tmp_path / "g_tst" / "raw_candidates.npz"),
                "--output",
                str(pred_npz),
            ]
        )
        == 0
    )

    eval_out = tmp_path / "eval_out"
    rc = eval_main(
        [
            "--dataset",
            str(test_h5),
            "--model-type",
            "external",
            "--predictions",
            str(pred_npz),
            "--run-name",
            "geom_smoke",
            "--output-dir",
            str(eval_out),
            "--angle-threshold",
            "1.0",
            "--epsilon-rate",
            "0.01",
            "--matching-mode",
            "closest",
            "--device",
            "cpu",
            "--workers",
            "0",
            "--strict-external",
            "--quiet",
        ]
    )
    assert rc == 0
    summary = json.loads((eval_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["filtered"]["mAP_standard"] == pytest.approx(1.0)
    assert summary["metrics"]["filtered"]["exact_match_rate"] == pytest.approx(1.0)


def test_geometric_hybrid_and_split_guards_prevent_test_leakage(tmp_path: Path):
    train_h5 = _write_h5(tmp_path / "Sym" / "train.h5", {"000001-citrus-clean": _symmetric_box_points(1)})
    valid_h5 = _write_h5(tmp_path / "Sym" / "valid.h5", {"000001-citrus-clean": _symmetric_box_points(1)})
    test_h5 = _write_h5(tmp_path / "Sym" / "test.h5", {"000002-citrus-clean": _symmetric_box_points(2)})

    # propose refuses train.h5
    with pytest.raises(ValueError, match="training split"):
        geom_cli.main(["propose", "--dataset", str(train_h5), "--output-dir", str(tmp_path / "bad"), "--workers", "1"])

    assert geom_cli.main(["propose", "--dataset", str(valid_h5), "--output-dir", str(tmp_path / "g_val"), "--workers", "1"]) == 0
    # calibrate refuses test.h5
    with pytest.raises(ValueError, match="restricted to valid.h5"):
        geom_cli.main(
            [
                "calibrate",
                "--dataset",
                str(test_h5),
                "--geom-candidates",
                str(tmp_path / "g_val" / "raw_candidates.npz"),
                "--output-json",
                str(tmp_path / "bad.json"),
            ]
        )

    # refine-net + hybrid calibration on valid.h5 -> apply on test.h5
    noisy_net = np.array([[0.999, 0.04, 0.0, 0.0, 0.0, 0.0, 0.99]], dtype=np.float32)
    net_val_npz = geom_cli.save_predictions_npz(tmp_path / "net_val.npz", ["000001-citrus-clean"], [noisy_net])
    net_tst_npz = geom_cli.save_predictions_npz(tmp_path / "net_tst.npz", ["000002-citrus-clean"], [noisy_net])

    assert (
        geom_cli.main(
            ["refine-net", "--dataset", str(valid_h5), "--predictions", str(net_val_npz), "--output-dir", str(tmp_path / "r_val"), "--workers", "1"]
        )
        == 0
    )
    assert (
        geom_cli.main(
            ["refine-net", "--dataset", str(test_h5), "--predictions", str(net_tst_npz), "--output-dir", str(tmp_path / "r_tst"), "--workers", "1"]
        )
        == 0
    )
    assert geom_cli.main(["propose", "--dataset", str(test_h5), "--output-dir", str(tmp_path / "g_tst"), "--workers", "1"]) == 0

    frozen_hyb = tmp_path / "frozen_hyb.json"
    assert (
        geom_cli.main(
            [
                "calibrate",
                "--dataset",
                str(valid_h5),
                "--geom-candidates",
                str(tmp_path / "g_val" / "raw_candidates.npz"),
                "--net-candidates",
                str(tmp_path / "r_val" / "raw_candidates.npz"),
                "--output-json",
                str(frozen_hyb),
            ]
        )
        == 0
    )
    hyb_npz = tmp_path / "hyb_tst.npz"
    assert (
        geom_cli.main(
            [
                "apply",
                "--frozen-json",
                str(frozen_hyb),
                "--operating-point",
                "best_f1",
                "--geom-candidates",
                str(tmp_path / "g_tst" / "raw_candidates.npz"),
                "--net-candidates",
                str(tmp_path / "r_tst" / "raw_candidates.npz"),
                "--output",
                str(hyb_npz),
            ]
        )
        == 0
    )
    loaded = geom_cli.load_external_predictions_npz(hyb_npz)
    assert len(loaded["000002-citrus-clean"]) == 3


def test_fast_baseline_calibration_apply_and_split_guards(tmp_path: Path):
    @dataclass
    class _FakePlane:
        normal: np.ndarray
        offset: float
        p99: float

    valid_h5 = _write_h5(tmp_path / "Sym" / "valid.h5", {"000001-citrus-clean": _symmetric_box_points(1)})
    test_h5 = _write_h5(tmp_path / "Sym" / "test.h5", {"000002-citrus-clean": _symmetric_box_points(2)})

    cands = [
        _FakePlane(np.array([1.0, 0.0, 0.0]), 0.0, 0.008),
        _FakePlane(np.array([0.0, 1.0, 0.0]), 0.0, 0.009),
        _FakePlane(np.array([0.0, 0.0, 1.0]), 0.0, 0.011),
        _FakePlane(np.array([1.0, 1.0, 0.0]) / np.sqrt(2), 0.0, 0.090),  # false positive
    ]
    pl, p99 = fast_cli.planes_from_fast(cands)
    val_raw = fast_cli.save_raw_candidates(
        tmp_path / "fast_val" / "raw_candidates.npz",
        ["000001-citrus-clean"],
        [pl],
        [p99],
        [0.01466],
        [0.1],
        {"upstream_commit": "0b1dbaa7"},
    )
    tst_raw = fast_cli.save_raw_candidates(
        tmp_path / "fast_tst" / "raw_candidates.npz",
        ["000002-citrus-clean"],
        [pl],
        [p99],
        [0.01466],
        [0.1],
        {"upstream_commit": "0b1dbaa7"},
    )

    with pytest.raises(ValueError, match="restricted to valid.h5"):
        fast_cli.main(
            [
                "calibrate",
                "--dataset",
                str(test_h5),
                "--raw-candidates",
                str(val_raw),
                "--output-json",
                str(tmp_path / "bad.json"),
            ]
        )

    frozen_fast = tmp_path / "frozen_fast.json"
    assert (
        fast_cli.main(
            [
                "calibrate",
                "--dataset",
                str(valid_h5),
                "--raw-candidates",
                str(val_raw),
                "--output-json",
                str(frozen_fast),
            ]
        )
        == 0
    )
    out_npz = tmp_path / "fast_tst_cal" / "predictions.npz"
    assert (
        fast_cli.main(
            [
                "apply",
                "--frozen-json",
                str(frozen_fast),
                "--operating-point",
                "best_f1",
                "--raw-candidates",
                str(tst_raw),
                "--output",
                str(out_npz),
            ]
        )
        == 0
    )
    eval_out = tmp_path / "eval_fast"
    rc = eval_main(
        [
            "--dataset",
            str(test_h5),
            "--model-type",
            "external",
            "--predictions",
            str(out_npz),
            "--run-name",
            "fast_smoke",
            "--output-dir",
            str(eval_out),
            "--angle-threshold",
            "1.0",
            "--epsilon-rate",
            "0.01",
            "--matching-mode",
            "closest",
            "--device",
            "cpu",
            "--workers",
            "0",
            "--strict-external",
            "--quiet",
        ]
    )
    assert rc == 0
    summary = json.loads((eval_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["filtered"]["mAP_standard"] == pytest.approx(1.0)
    assert summary["metrics"]["filtered"]["exact_match_rate"] == pytest.approx(1.0)
