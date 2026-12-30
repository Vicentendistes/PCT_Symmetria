"""Unit and end-to-end CPU tests for scripts/eval_rotation_consistency.py (I-12)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from scripts import eval_rotation_consistency as erc
from src.model.LightningSymmetryModel import LightningSymmetryModel


def _write_synthetic_h5(path: Path, shapes: list[tuple[str, np.ndarray, np.ndarray]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as h5f:
        for sid, pts, gt in shapes:
            grp = h5f.create_group(sid)
            grp.create_dataset("points", data=np.asarray(pts, dtype=np.float32))
            grp.create_dataset("planar_symmetries", data=np.asarray(gt, dtype=np.float32))
    return path


def _make_symmetric_cloud(rng: np.random.Generator, n_pts: int = 64) -> np.ndarray:
    """Create a cloud symmetric across x=0 and y=0."""
    half = rng.uniform(0.1, 0.8, size=(n_pts // 4, 3))
    pts = np.concatenate(
        [
            half,
            half * np.array([-1.0, 1.0, 1.0]),
            half * np.array([1.0, -1.0, 1.0]),
            half * np.array([-1.0, -1.0, 1.0]),
        ],
        axis=0,
    )
    return pts.astype(np.float32)


def test_generate_so3_rotations_properties_and_determinism():
    r1 = erc.generate_so3_rotations(8, seed=12345)
    r2 = erc.generate_so3_rotations(8, seed=12345)
    r3 = erc.generate_so3_rotations(8, seed=99999)

    assert r1.shape == (8, 3, 3)
    assert np.array_equal(r1, r2)
    assert not np.allclose(r1[1:], r3[1:])
    assert np.allclose(r1[0], np.eye(3), atol=1e-15)

    for idx in range(8):
        R = r1[idx]
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12
        assert float(np.max(np.abs(R.T @ R - np.eye(3)))) < 1e-12
        if idx > 0:
            # Non-identity random rotation should differ meaningfully from I_3
            assert float(np.linalg.norm(R - np.eye(3))) > 1e-2


def test_rotate_points_and_derotate_planes_exact_roundtrip():
    rots = erc.generate_so3_rotations(5, seed=7)
    pts = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.5, -0.3]], dtype=np.float32)
    gt_n = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    gt_c = np.array([[0.0, 0.2, -0.1], [0.3, 0.0, 0.4]], dtype=np.float64)

    for R in rots:
        pts_rot = erc.rotate_points(pts, R)
        # Rotate plane into rotated frame: n_rot = n @ R.T, c_rot = c @ R.T
        n_rot = gt_n @ R.T
        c_rot = gt_c @ R.T
        planes_rot = np.column_stack([n_rot, c_rot, np.array([0.99, 0.95])]).astype(np.float32)
        derot = erc.derotate_planes(planes_rot, R)
        assert derot.shape == (2, 7)
        assert np.allclose(derot[:, 0:3], gt_n, atol=1e-5)
        assert np.allclose(derot[:, 3:6], gt_c, atol=1e-5)
        assert np.allclose(derot[:, 6], [0.99, 0.95], atol=1e-6)
        # Check plane equation invariant: n_rot . (x_rot - c_rot) == n . (x - c)
        lhs = (pts_rot.astype(np.float64) - c_rot[0]) @ n_rot[0]
        rhs = (pts.astype(np.float64) - gt_c[0]) @ gt_n[0]
        assert np.allclose(lhs, rhs, atol=1e-5)

    empty = erc.derotate_planes(np.empty((0, 7), dtype=np.float32), rots[1])
    assert empty.shape == (0, 7)


def test_hungarian_matching_antipodal_permutation_and_cardinality_penalties():
    # Two planes: x=0 and y=0; second set flips sign of first normal, swaps order, shifts center in-plane
    a = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.95],
        ],
        dtype=np.float32,
    )
    b = np.array(
        [
            [0.0, -1.0, 0.0, 0.4, 0.0, -0.2, 0.92],  # antipodal + tangent shift -> d_sym = 0
            [-1.0, 0.0, 0.0, 0.0, 0.3, 0.5, 0.98],
        ],
        dtype=np.float32,
    )
    res = erc.match_plane_sets_hungarian(a, b, bbox_diag=2.0, epsilon_rate=0.01)
    assert res["exact_count_match"] is True
    assert res["matched_count"] == 2
    assert float(np.max(res["angles_deg"])) < 1e-5
    assert float(np.max(res["dist_rel"])) < 1e-6
    assert res["tp_ang_1deg"] == 2
    assert res["tp_geom_1deg"] == 2

    # Extra plane in b must penalize exact_count_match and set F1 denominator (2 + 3 = 5)
    c_extra = np.vstack([b, np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.91]], dtype=np.float32)])
    res_extra = erc.match_plane_sets_hungarian(a, c_extra, bbox_diag=2.0, epsilon_rate=0.01)
    assert res_extra["exact_count_match"] is False
    assert res_extra["abs_count_diff"] == 1
    assert res_extra["matched_count"] == 2
    agg_extra = erc._summarize_pair_comparisons([res_extra], [0.0], 0.01)
    assert math.isclose(agg_extra["micro_set_f1_ang_1deg"], 4.0 / 5.0, rel_tol=1e-9)

    # One-empty pair must NOT look stable in set F1 or coverage
    res_empty = erc.match_plane_sets_hungarian(a, np.empty((0, 7), dtype=np.float32), bbox_diag=2.0)
    assert res_empty["one_empty"] is True
    assert res_empty["matched_count"] == 0
    assert res_empty["abs_count_diff"] == 2
    agg_empty = erc._summarize_pair_comparisons([res_empty], [], 0.01)
    assert agg_empty["matched_pair_coverage_rate"] == 0.0
    assert agg_empty["micro_set_f1_ang_2deg"] == 0.0


def test_select_stratified_subset_excludes_degenerate_and_is_deterministic(tmp_path: Path):
    rng = np.random.default_rng(0)
    shapes = []
    # 6 astroid (m=2), 6 citrus (m=3), 4 m_convexities (m=5), 5 cylinder (excluded), 5 revolution (excluded)
    for i in range(6):
        pts = _make_symmetric_cloud(rng)
        gt = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=np.float32)
        shapes.append((f"{i:06d}-astroid-clean", pts, gt))
    for i in range(6, 12):
        pts = _make_symmetric_cloud(rng)
        gt = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=np.float32)
        shapes.append((f"{i:06d}-citrus-uniform", pts, gt))
    for i in range(12, 16):
        pts = _make_symmetric_cloud(rng)
        gt = np.tile(np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float32), (5, 1))
        shapes.append((f"{i:06d}-m_convexities-clean", pts, gt))
    for i in range(16, 21):
        pts = _make_symmetric_cloud(rng)
        shapes.append((f"{i:06d}-cylinder-clean", pts, np.array([[0, 0, 1, 0, 0, 0]], dtype=np.float32)))
    for i in range(21, 26):
        pts = _make_symmetric_cloud(rng)
        shapes.append((f"{i:06d}-revolution-clean", pts, np.empty((0, 6), dtype=np.float32)))

    ds = _write_synthetic_h5(tmp_path / "test.h5", shapes)
    sub1 = erc.select_stratified_subset(ds, num_shapes=8, seed=42)
    sub2 = erc.select_stratified_subset(ds, num_shapes=8, seed=42)

    assert sub1 == sub2
    assert len(sub1) == 8
    assert all("cylinder" not in s and "revolution" not in s for s in sub1)
    # Every non-empty filtered stratum must be represented
    cats = {s.split("-")[1] for s in sub1}
    assert cats == {"astroid", "citrus", "m_convexities"}

    # num_shapes=0 returns all 16 eligible shapes
    all_elig = erc.select_stratified_subset(ds, num_shapes=0, seed=42)
    assert len(all_elig) == 16


def test_analyze_equivariant_vs_non_equivariant_synthetic(tmp_path: Path):
    rng = np.random.default_rng(11)
    gt2 = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=np.float32)
    gt3 = np.array(
        [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=np.float32
    )
    shapes = [
        ("000001-astroid-clean", _make_symmetric_cloud(rng), gt2),
        ("000002-astroid-clean", _make_symmetric_cloud(rng), gt2),
        ("000003-citrus-clean", _make_symmetric_cloud(rng), gt3),
    ]
    ds = _write_synthetic_h5(tmp_path / "test.h5", shapes)
    shape_ids = [s[0] for s in shapes]
    rots = erc.generate_so3_rotations(8, seed=99)

    # Case A: perfectly equivariant predictor (outputs R*gt with random sign flips & order)
    eq_derot: list[list[np.ndarray]] = []
    # Case B: non-equivariant predictor (always outputs canonical gt regardless of R!)
    noneq_derot: list[list[np.ndarray]] = []
    for _sid, _pts, gt in shapes:
        eq_per_rot = []
        noneq_per_rot = []
        for r_idx, R in enumerate(rots):
            # Equivariant model predicts rotated GT, then derotates back to canonical GT
            signs = rng.choice([-1.0, 1.0], size=(gt.shape[0], 1))
            n_rot = (gt[:, 0:3].astype(np.float64) * signs) @ R.T
            c_rot = gt[:, 3:6].astype(np.float64) @ R.T
            perm = rng.permutation(gt.shape[0])
            pl_rot = np.column_stack([n_rot[perm], c_rot[perm], np.full(gt.shape[0], 0.98)]).astype(np.float32)
            eq_per_rot.append(erc.derotate_planes(pl_rot, R))

            # Non-equivariant model memorizes canonical axes in rotated frame -> derotated planes drift by R^T
            pl_fixed = np.column_stack([gt[:, 0:3], gt[:, 3:6], np.full(gt.shape[0], 0.98)]).astype(np.float32)
            noneq_per_rot.append(erc.derotate_planes(pl_fixed, R))
        eq_derot.append(eq_per_rot)
        noneq_derot.append(noneq_per_rot)

    eq_m, eq_rows, eq_by_m = erc.analyze_rotation_consistency(
        dataset_path=ds, shape_ids=shape_ids, rotations_so3=rots, derotated_planes=eq_derot
    )
    assert eq_m["criteria_i12"]["meets_equivariant_vs_identity"] is True
    assert eq_m["criteria_i12"]["meets_equivariant_all_pairs"] is True
    assert eq_m["rotational_stability"]["vs_identity"]["median_deg"] < 1e-4
    assert eq_m["rotational_stability"]["vs_identity"]["pct_lt_2deg"] == 100.0
    assert eq_m["accuracy_vs_gt"]["at_1deg"]["filtered_across_rotations"]["mAP_standard"]["mean"] == pytest.approx(1.0)
    assert eq_m["accuracy_vs_gt"]["at_1deg"]["filtered_across_rotations"]["mAP_standard"]["std"] == pytest.approx(0.0)
    assert eq_m["by_order_m"]["2"]["count_stability"]["exact_k_constant_rate"] == 1.0
    assert eq_m["by_order_m"]["3"]["count_stability"]["k_match_gt_all_rot_rate"] == 1.0
    assert len(eq_rows) == 3 and len(eq_by_m) == 2

    noneq_m, _, _ = erc.analyze_rotation_consistency(
        dataset_path=ds, shape_ids=shape_ids, rotations_so3=rots, derotated_planes=noneq_derot
    )
    assert noneq_m["criteria_i12"]["meets_equivariant_vs_identity"] is False
    assert noneq_m["criteria_i12"]["meets_non_equivariant_vs_identity"] is True
    assert noneq_m["rotational_stability"]["vs_identity"]["median_deg"] > 5.0
    # At r=0, non-equivariant model gets 1.0 mAP; at r>0 it collapses -> large negative delta!
    assert noneq_m["accuracy_vs_gt"]["at_1deg"]["r0_vs_non_identity_mean_delta"]["mAP_standard"] < -0.5


def test_guards_refuse_train_split_and_foreign_output(tmp_path: Path):
    train_h5 = _write_synthetic_h5(
        tmp_path / "train.h5",
        [("000001-astroid-clean", np.zeros((16, 3), dtype=np.float32), np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float32))],
    )
    with pytest.raises(ValueError, match="training split"):
        erc.refuse_train_split(train_h5)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "traceability": {
                    "dataset_name": "other_dataset",
                    "dataset_path": "/tmp/other_dataset/test.h5",
                    "checkpoint_sha256": "aaaa" * 16,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        erc.refuse_foreign_output(out_dir, tmp_path / "test.h5", "bbbb" * 16, overwrite=False)
    # --overwrite allows it
    erc.refuse_foreign_output(out_dir, tmp_path / "test.h5", "bbbb" * 16, overwrite=True)


@pytest.mark.parametrize("head_type,expected_ms", [("global", 1), ("dense", 10)])
def test_end_to_end_cli_and_from_predictions_cpu_parity(tmp_path: Path, head_type: str, expected_ms: int):
    torch.manual_seed(0)
    rng = np.random.default_rng(5)
    gt2 = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], dtype=np.float32)
    shapes = [
        (f"{i:06d}-astroid-clean", _make_symmetric_cloud(rng, n_pts=32), gt2)
        for i in range(4)
    ]
    ds = _write_synthetic_h5(tmp_path / "mini_ds" / "test.h5", shapes)

    # Tiny LightningSymmetryModel checkpoint saved cleanly on CPU
    model = LightningSymmetryModel(
        encoder_type="PointNet",
        head_type=head_type,
        hidden_dim=16,
        amount_of_plane_normals_predicted=4,
        w_rsd=0.0,
    )
    ckpt_path = tmp_path / "runs" / f"tiny_{head_type}" / "checkpoints" / "best.ckpt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    import lightning

    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
        },
        ckpt_path,
    )

    out_live = tmp_path / f"eval_live_{head_type}"
    rc = erc.main(
        [
            "--checkpoint", str(ckpt_path),
            "--dataset", str(ds),
            "--output-dir", str(out_live),
            "--num-shapes", "4",
            "--num-rotations", "4",
            "--conf-threshold", "0.0",  # guarantee non-empty candidates from random init
            "--device", "cpu",
            "--batch-size", "2",
            "--no-progress",
        ]
    )
    assert rc == 0
    s_live = json.loads((out_live / "summary.json").read_text(encoding="utf-8"))
    assert s_live["config"]["postprocess_params"]["dbscan_min_samples"] == expected_ms
    assert s_live["config"]["num_rotations"] == 4
    assert s_live["traceability"]["num_shapes"] == 4
    assert (out_live / "derotated_predictions.npz").is_file()
    assert (out_live / "per_shape.csv").is_file()
    assert (out_live / "by_order_m.csv").is_file()

    # Independent CPU re-scoring from saved derotated_predictions.npz must match 100% identically
    out_re = tmp_path / f"eval_re_{head_type}"
    rc_re = erc.main(
        [
            "--from-predictions", str(out_live / "derotated_predictions.npz"),
            "--dataset", str(ds),
            "--output-dir", str(out_re),
            "--no-progress",
        ]
    )
    assert rc_re == 0
    s_re = json.loads((out_re / "summary.json").read_text(encoding="utf-8"))
    assert s_re["rotational_stability"] == s_live["rotational_stability"]
    assert s_re["accuracy_vs_gt"] == s_live["accuracy_vs_gt"]
    assert s_re["by_order_m"] == s_live["by_order_m"]
    assert s_re["criteria_i12"] == s_live["criteria_i12"]
    assert (out_re / "per_shape.csv").read_text(encoding="utf-8") == (out_live / "per_shape.csv").read_text(encoding="utf-8")
    assert (out_re / "by_order_m.csv").read_text(encoding="utf-8") == (out_live / "by_order_m.csv").read_text(encoding="utf-8")
