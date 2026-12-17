"""Comprehensive unit, equivalence, and CLI tests for the unified evaluator."""

from __future__ import annotations

import csv
import json
import math
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from src.metrics.adapters import (
    evaluate_external_predictions,
    load_external_predictions,
    save_predictions_npz,
)
from src.metrics.core import (
    aggregate_group,
    aggregate_results,
    compute_bbox_diagonal,
    evaluate_shape,
    parse_shape_metadata,
)
from src.metrics.eval_script import (
    calculate_metrics_from_predictions,
    get_match_sequence_plane_symmetry,
)
from src.metrics.evaluate import main as evaluate_cli_main
from src.metrics.postprocess import (
    PostprocessConfig,
    consolidate_candidates_dbscan,
    consolidate_candidates_slot_agg_nms,
    init_cpu_worker,
    process_dense_chunk_task,
    process_dense_shape_task,
)


@pytest.fixture
def work_dir() -> Path:
    """Create a temporary directory cleanly without relying on pytest-of-<user> on Windows."""
    with tempfile.TemporaryDirectory(prefix="sym_eval_test_") as d:
        yield Path(d)


def _unit_cube_points() -> np.ndarray:
    """8 corners of [-1, 1]^3 -> bbox diagonal = sqrt(12) = 3.4641016..."""
    coords = [-1.0, 1.0]
    pts = [[x, y, z] for x in coords for y in coords for z in coords]
    return np.asarray(pts, dtype=np.float32)


def _rotated_normal_xy(angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    return np.asarray([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Core ranking & mAP_Symmetria vs mAP_standard tests
# ---------------------------------------------------------------------------


def test_four_gt_one_tp_first_exposes_symmetria_bias() -> None:
    """4 GT planes, 1 TP at rank 1 -> AP_Sym=1.0, AP_Std=0.25, PHC=1.0, Recall=0.25."""
    pts = _unit_cube_points()
    gt = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1 / math.sqrt(2), 1 / math.sqrt(2), 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    pred = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99]], dtype=np.float64)

    rec = evaluate_shape(pts, pred, gt, shape_id="0001-astroid-clean")
    assert rec.tp == 1
    assert rec.fp == 0
    assert rec.fn == 3
    assert math.isclose(rec.ap_symmetria, 1.0, abs_tol=1e-9)
    assert math.isclose(rec.ap_standard, 0.25, abs_tol=1e-9)
    assert math.isclose(rec.phc, 1.0, abs_tol=1e-9)
    assert math.isclose(rec.shape_precision, 1.0, abs_tol=1e-9)
    assert math.isclose(rec.shape_recall, 0.25, abs_tol=1e-9)
    assert rec.exact_match is False


def test_two_gt_ranking_order_tp_fp_tp_fp_vs_fp_tp_tp_fp() -> None:
    """Compare [TP, FP, TP, FP] vs [FP, TP, TP, FP] on 2 GT planes."""
    pts = _unit_cube_points()
    gt = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Wrong plane normals (45 deg and 135 deg from X/Y)
    fp1 = [1 / math.sqrt(2), 1 / math.sqrt(2), 0.0, 0.0, 0.0, 0.0]
    fp2 = [1 / math.sqrt(2), -1 / math.sqrt(2), 0.0, 0.0, 0.0, 0.0]

    # Case A: [TP, FP, TP, FP]
    preds_a = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99],
            [*fp1, 0.98],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.97],
            [*fp2, 0.96],
        ],
        dtype=np.float64,
    )
    rec_a = evaluate_shape(pts, preds_a, gt)
    expected_a = (1.0 / 1.0 + 2.0 / 3.0) / 2.0
    assert math.isclose(rec_a.ap_symmetria, expected_a, abs_tol=1e-9)
    assert math.isclose(rec_a.ap_standard, expected_a, abs_tol=1e-9)
    assert math.isclose(rec_a.phc, 1.0, abs_tol=1e-9)
    assert rec_a.exact_match is False  # FP = 2

    # Case B: [FP, TP, TP, FP]
    preds_b = np.array(
        [
            [*fp1, 0.99],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.98],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.97],
            [*fp2, 0.96],
        ],
        dtype=np.float64,
    )
    rec_b = evaluate_shape(pts, preds_b, gt)
    expected_b = (1.0 / 2.0 + 2.0 / 3.0) / 2.0
    assert math.isclose(rec_b.ap_symmetria, expected_b, abs_tol=1e-9)
    assert math.isclose(rec_b.ap_standard, expected_b, abs_tol=1e-9)
    assert math.isclose(rec_b.phc, 0.0, abs_tol=1e-9)


def test_duplicate_predictions_on_same_gt_yield_one_tp_one_fp() -> None:
    """Two predictions within 1° of the same GT -> 1 TP (highest conf) + 1 FP."""
    pts = _unit_cube_points()
    gt = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    n_close_1 = _rotated_normal_xy(0.4)
    n_close_2 = _rotated_normal_xy(0.1)

    # Higher confidence is 0.4 deg, lower confidence is 0.1 deg -> rank 1 wins
    preds = np.array(
        [
            [*n_close_2, 0.0, 0.0, 0.0, 0.91],
            [*n_close_1, 0.0, 0.0, 0.0, 0.99],
        ],
        dtype=np.float64,
    )
    rec = evaluate_shape(pts, preds, gt)
    assert rec.tp == 1
    assert rec.fp == 1
    assert rec.fn == 0
    assert math.isclose(rec.phc, 1.0, abs_tol=1e-9)
    assert math.isclose(rec.ap_standard, 1.0, abs_tol=1e-9)
    # Highest confidence (0.99 -> 0.4 deg) must be the matched TP
    assert math.isclose(rec.tp_angle_errors_deg[0], 0.4, abs_tol=1e-5)


# ---------------------------------------------------------------------------
# 2. Joint official criterion (angle AND distance), sorting, external normals
# ---------------------------------------------------------------------------


def test_joint_angle_and_distance_criterion() -> None:
    """Angle <= 1° but distance > 1% diag MUST be FP; antipodal normals MUST be TP."""
    pts = _unit_cube_points()
    diag = compute_bbox_diagonal(pts)
    gt = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    # Passes angle (0 deg) but fails distance (2% of diag > 1%)
    pred_bad_dist = np.array([[1.0, 0.0, 0.0, 0.02 * diag, 0.0, 0.0, 0.99]])
    rec_bad_dist = evaluate_shape(pts, pred_bad_dist, gt)
    assert rec_bad_dist.tp == 0
    assert rec_bad_dist.fp == 1
    assert rec_bad_dist.fn == 1

    # Fails angle (1.5 deg) but passes distance (0)
    n_bad_ang = _rotated_normal_xy(1.5)
    pred_bad_ang = np.array([[*n_bad_ang, 0.0, 0.0, 0.0, 0.99]])
    rec_bad_ang = evaluate_shape(pts, pred_bad_ang, gt)
    assert rec_bad_ang.tp == 0
    assert rec_bad_ang.fp == 1

    # Passes both with antipodal normal (-1, 0, 0) and 0.5% diag offset
    pred_good = np.array([[-1.0, 0.0, 0.0, 0.005 * diag, 0.0, 0.0, 0.99]])
    rec_good = evaluate_shape(pts, pred_good, gt)
    assert rec_good.tp == 1
    assert rec_good.fp == 0
    assert rec_good.exact_match is True
    assert math.isclose(rec_good.tp_angle_errors_deg[0], 0.0, abs_tol=1e-7)
    assert math.isclose(rec_good.tp_dist_errors_rel[0], 0.005, abs_tol=1e-7)


def test_unnormalized_and_zero_external_normals() -> None:
    """External non-unit normals are normalized safely; zero vectors become FPs without NaN."""
    pts = _unit_cube_points()
    gt = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    preds = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99],  # zero vector -> must be FP
            [0.0, 7.5, 0.0, 0.0, 0.0, 0.0, 0.95],  # non-unit -> normalized -> TP
        ],
        dtype=np.float64,
    )
    rec = evaluate_shape(pts, preds, gt)
    assert rec.tp == 1
    assert rec.fp == 1
    assert math.isclose(rec.phc, 0.0, abs_tol=1e-9)
    assert math.isclose(rec.ap_standard, 0.5, abs_tol=1e-9)
    assert math.isclose(rec.tp_angle_errors_deg[0], 0.0, abs_tol=1e-7)


def test_matching_mode_closest_vs_first() -> None:
    """When 2 GTs fall inside threshold, 'closest' picks the nearest regardless of order."""
    pts = _unit_cube_points()
    gt = np.array(
        [
            [*_rotated_normal_xy(0.8), 0.0, 0.0, 0.0],
            [*_rotated_normal_xy(0.1), 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    pred = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99]], dtype=np.float64)

    rec_closest = evaluate_shape(pts, pred, gt, matching_mode="closest")
    rec_first = evaluate_shape(pts, pred, gt, matching_mode="first")
    assert math.isclose(rec_closest.tp_angle_errors_deg[0], 0.1, abs_tol=1e-5)
    assert math.isclose(rec_first.tp_angle_errors_deg[0], 0.8, abs_tol=1e-5)


# ---------------------------------------------------------------------------
# 3. Empty & K=0 edge cases
# ---------------------------------------------------------------------------


def test_empty_and_k_zero_cases() -> None:
    pts = _unit_cube_points()
    gt_empty = np.empty((0, 6), dtype=np.float64)
    pred_empty = np.empty((0, 7), dtype=np.float64)
    pred_one = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95]])
    gt_two = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )

    # K=0, P=0 -> perfect empty match
    r00 = evaluate_shape(pts, pred_empty, gt_empty, shape_id="001-revolution-clean")
    assert r00.ap_symmetria == 1.0
    assert r00.ap_standard == 1.0
    assert r00.phc == 1.0
    assert r00.shape_precision == 1.0
    assert r00.shape_recall == 1.0
    assert r00.exact_match is True
    assert r00.fp == 0

    # K=0, P=1 -> 0.0 + 1 FP
    r01 = evaluate_shape(pts, pred_one, gt_empty, shape_id="002-revolution-clean")
    assert r01.ap_symmetria == 0.0
    assert r01.ap_standard == 0.0
    assert r01.phc == 0.0
    assert r01.shape_precision == 0.0
    assert r01.shape_recall == 0.0
    assert r01.exact_match is False
    assert r01.fp == 1

    # K=2, P=0 -> 0.0 + 2 FN
    r20 = evaluate_shape(pts, pred_empty, gt_two, shape_id="003-citrus-clean")
    assert r20.ap_symmetria == 0.0
    assert r20.ap_standard == 0.0
    assert r20.phc == 0.0
    assert r20.fn == 2
    assert r20.exact_match is False


# ---------------------------------------------------------------------------
# 4. MAE bug fix, Micro vs Macro aggregation, Filtered & Breakdowns
# ---------------------------------------------------------------------------


def test_mae_zero_degree_preserved_and_micro_vs_macro_distinct() -> None:
    """0.0° TPs are preserved, and micro MAE != macro MAE when TP counts differ."""
    pts = _unit_cube_points()
    # Shape A: 1 TP with 0.9° error
    gt_a = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    pred_a = np.array([[*_rotated_normal_xy(0.9), 0.0, 0.0, 0.0, 0.99]])
    rec_a = evaluate_shape(pts, pred_a, gt_a, shape_id="001-citrus-clean")

    # Shape B: 3 TPs with 0.0° error (distinct orthogonal planes)
    gt_b = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ]
    )
    pred_b = np.hstack([gt_b, np.full((3, 1), 0.99)])
    rec_b = evaluate_shape(pts, pred_b, gt_b, shape_id="002-citrus-gaussian")

    agg = aggregate_group([rec_a, rec_b])
    # Micro MAE = (0.9 + 0 + 0 + 0) / 4 = 0.225
    # Macro MAE = (0.9 + 0.0) / 2 = 0.45
    assert math.isclose(agg["mae_deg_micro"], 0.225, abs_tol=1e-5)
    assert math.isclose(agg["mae_deg_macro"], 0.45, abs_tol=1e-5)
    assert agg["exact_match_rate"] == 1.0


def test_micro_vs_macro_recall_and_filtered_exclusion() -> None:
    pts = _unit_cube_points()
    # Shape 1: citrus, K=1, TP=1
    r1 = evaluate_shape(
        pts,
        np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99]]),
        np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        shape_id="001-citrus-clean",
    )
    # Shape 2: astroid, K=3, TP=0
    gt3 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ]
    )
    r2 = evaluate_shape(pts, np.empty((0, 7)), gt3, shape_id="002-astroid-gaussian")
    # Shape 3: revolution, K=0, P=0 (excluded in filtered)
    r3 = evaluate_shape(
        pts, np.empty((0, 7)), np.empty((0, 6)), shape_id="003-revolution-clean"
    )

    res = aggregate_results([r1, r2, r3])
    flt = res["filtered"]
    assert flt["count"] == 2
    assert flt["excluded_count"] == 1
    assert flt["excluded_categories_present"] == ["revolution"]
    # Filtered micro recall = 1 / (1 + 3) = 0.25; macro recall = (1.0 + 0.0) / 2 = 0.5
    assert math.isclose(flt["micro_recall"], 0.25, abs_tol=1e-6)
    assert math.isclose(flt["macro_recall_per_shape"], 0.5, abs_tol=1e-6)
    assert set(res["by_k"].keys()) == {"0", "1", "3"}
    assert set(res["by_perturbation"].keys()) == {"clean", "gaussian"}
    assert parse_shape_metadata("10654ea604644c8eca7ed590d69b9804") == (
        "unknown",
        "unknown",
    )


# ---------------------------------------------------------------------------
# 5. Exact numerical equivalence vs legacy eval_script.py
# ---------------------------------------------------------------------------


def test_core_matches_legacy_eval_script_exactly() -> None:
    """Verify core.py reproduces eval_script.py mAP_Symmetria and PHC to < 1e-6."""
    rng = np.random.default_rng(42)
    angle_deg = 1.0
    eps_rate = 0.01
    conf_thresh = 0.5
    pdict = {
        "eps": eps_rate,
        "theta": 1.0 - math.cos(math.radians(angle_deg)),
        "confidence_threshold": conf_thresh,
        "rot_angle_threshold": 0.01,
    }

    legacy_items = []
    records = []

    for i in range(60):
        pts = rng.uniform(-1.0, 1.0, size=(128, 3)).astype(np.float32)
        k_gt = int(rng.integers(0, 6))
        if k_gt > 0:
            raw_n = rng.normal(size=(k_gt, 3))
            gt_n = raw_n / np.linalg.norm(raw_n, axis=1, keepdims=True)
            gt_p = rng.uniform(-0.05, 0.05, size=(k_gt, 3))
            gt = np.hstack([gt_n, gt_p]).astype(np.float32)
        else:
            gt = np.empty((0, 6), dtype=np.float32)

        # Mix of near-exact perturbed GT planes + random distractor planes
        pred_rows = []
        for g in gt:
            if rng.random() < 0.7:
                # small perturbation inside or near 1 deg
                n = g[:3] + rng.normal(scale=0.006, size=3)
                n = n / np.linalg.norm(n)
                p = g[3:6] + rng.normal(scale=0.01, size=3)
                conf = rng.uniform(0.3, 1.0)
                pred_rows.append(np.concatenate([n, p, [conf]]))
        for _ in range(int(rng.integers(0, 4))):
            n = rng.normal(size=3)
            n = n / np.linalg.norm(n)
            p = rng.uniform(-0.2, 0.2, size=3)
            conf = rng.uniform(0.3, 1.0)
            pred_rows.append(np.concatenate([n, p, [conf]]))

        preds = (
            np.asarray(pred_rows, dtype=np.float32)
            if pred_rows
            else np.empty((0, 7), dtype=np.float32)
        )

        legacy_items.append(
            [
                torch.from_numpy(pts).unsqueeze(0),
                torch.from_numpy(preds).unsqueeze(0),
                [torch.from_numpy(gt)],
            ]
        )
        records.append(
            evaluate_shape(
                pts,
                preds,
                gt,
                shape_id=f"{i:04d}-citrus-clean",
                angle_threshold_deg=angle_deg,
                epsilon_rate=eps_rate,
                eval_conf_threshold=conf_thresh,
                matching_mode="first",
            )
        )

    legacy_map, legacy_phc, _ = calculate_metrics_from_predictions(
        legacy_items, get_match_sequence_plane_symmetry, pdict
    )
    new_agg = aggregate_group(records)

    assert abs(float(legacy_map) - new_agg["mAP_symmetria"]) < 1e-5
    assert abs(float(legacy_phc) - new_agg["PHC"]) < 1e-5


# ---------------------------------------------------------------------------
# 6. Post-processing DBSCAN & cluster representatives
# ---------------------------------------------------------------------------


def test_dbscan_consolidation_and_antipodal_mean() -> None:
    """Antipodal normals (+n and -n) cluster together and do not cancel in 'mean' mode."""
    rng = np.random.default_rng(7)
    # 20 candidates around +X / -X and 20 around +Y
    c1 = np.tile([1.0, 0.0, 0.0], (20, 1)) + rng.normal(scale=0.005, size=(20, 3))
    c1[:10] *= -1.0  # flip half to -X
    c1 /= np.linalg.norm(c1, axis=1, keepdims=True)

    c2 = np.tile([0.0, 1.0, 0.0], (20, 1)) + rng.normal(scale=0.005, size=(20, 3))
    c2 /= np.linalg.norm(c2, axis=1, keepdims=True)

    normals = np.vstack([c1, c2]).astype(np.float32)
    confs = rng.uniform(0.91, 0.99, size=(40,)).astype(np.float32)
    centers = np.zeros((40, 3), dtype=np.float32)

    for rep in ("max_conf", "mean", "medoid"):
        out = consolidate_candidates_dbscan(
            normals, confs, centers, eps=0.015, min_samples=10, cluster_rep=rep
        )
        assert out.shape == (2, 7)
        # Every extracted normal must be unit norm and close to X or Y axis
        for row in out:
            n = row[:3]
            assert math.isclose(float(np.linalg.norm(n)), 1.0, abs_tol=1e-4)
            assert max(abs(n[0]), abs(n[1])) > 0.999

    # Too few candidates -> empty
    empty = consolidate_candidates_dbscan(
        normals[:5], confs[:5], centers[:5], eps=0.015, min_samples=10
    )
    assert empty.shape == (0, 7)


def test_dbscan_veronese_backends_match_precomputed_exactly() -> None:
    """veronese_ball_tree and veronese_kd_tree match precomputed exactly (including equator)."""
    rng = np.random.default_rng(99)
    # Clusters centered right on the equator (z=0) and poles, with random +/- sign flips
    anchors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
        ]
    )
    clusters = []
    for a in anchors:
        pts = np.tile(a, (30, 1)) + rng.normal(scale=0.008, size=(30, 3))
        signs = rng.choice([-1.0, 1.0], size=(30, 1))
        pts = pts * signs
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        clusters.append(pts)
    # Add isolated noise normals
    noise = rng.normal(size=(15, 3))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    normals = np.vstack(clusters + [noise]).astype(np.float32)
    confs = rng.uniform(0.91, 0.999, size=(len(normals),)).astype(np.float32)
    centers = rng.normal(scale=0.01, size=(len(normals), 3)).astype(np.float32)

    ref = consolidate_candidates_dbscan(
        normals, confs, centers, eps=0.015, min_samples=10, dbscan_backend="precomputed"
    )
    ref_sorted = ref[np.argsort(-ref[:, 6])]

    for backend in ("veronese_ball_tree", "veronese_kd_tree"):
        got = consolidate_candidates_dbscan(
            normals, confs, centers, eps=0.015, min_samples=10, dbscan_backend=backend
        )
        assert got.shape == ref.shape == (4, 7)
        got_sorted = got[np.argsort(-got[:, 6])]
        assert np.allclose(got_sorted, ref_sorted, atol=1e-6)


def test_parallel_chunk_matches_sequential_exactly() -> None:
    """ProcessPoolExecutor chunk processing must be bit-for-bit identical to sequential."""
    rng = np.random.default_rng(123)
    pts = _unit_cube_points()
    gt = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    post_kwargs = PostprocessConfig().to_dict()
    eval_kwargs = {
        "angle_threshold_deg": 1.0,
        "epsilon_rate": 0.01,
        "eval_conf_threshold": 0.9,
        "matching_mode": "closest",
    }

    payloads = []
    for i in range(12):
        c1 = np.tile([1.0, 0.0, 0.0], (25, 1)) + rng.normal(scale=0.004, size=(25, 3))
        c1 /= np.linalg.norm(c1, axis=1, keepdims=True)
        confs = rng.uniform(0.91, 0.99, size=(25,)).astype(np.float32)
        centers = rng.normal(scale=0.002, size=(25, 3)).astype(np.float32)
        payloads.append(
            (
                f"{i:04d}-citrus-clean",
                "citrus",
                "clean",
                pts,
                gt,
                c1.astype(np.float32),
                confs,
                centers,
                post_kwargs,
                eval_kwargs,
                True,
            )
        )

    seq_out = [process_dense_shape_task(p) for p in payloads]

    with ProcessPoolExecutor(max_workers=2, initializer=init_cpu_worker) as pool:
        futs = [
            pool.submit(process_dense_chunk_task, payloads[i : i + 4])
            for i in range(0, len(payloads), 4)
        ]
        par_out = [item for fut in futs for item in fut.result()]

    assert len(seq_out) == len(par_out)
    for (r_s, p_s, *_), (r_p, p_p, *_) in zip(seq_out, par_out):
        assert r_s == r_p
        assert np.array_equal(p_s, p_p)


# ---------------------------------------------------------------------------
# 7. External predictions (.npz & .jsonl) + CLI end-to-end test
# ---------------------------------------------------------------------------


def test_external_npz_jsonl_and_cli_end_to_end(work_dir: Path) -> None:
    tmp_path = work_dir
    h5_path = tmp_path / "mini_test.h5"
    pts = _unit_cube_points()
    gt_citrus = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    gt_rev = np.empty((0, 6), dtype=np.float32)

    with h5py.File(h5_path, "w") as f:
        g1 = f.create_group("0001-citrus-clean")
        g1.create_dataset("points", data=pts)
        g1.create_dataset("planar_symmetries", data=gt_citrus)

        g2 = f.create_group("0002-revolution-gaussian")
        g2.create_dataset("points", data=pts)
        g2.create_dataset("planar_symmetries", data=gt_rev)

    pred_citrus = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95]], dtype=np.float32)
    pred_rev = np.empty((0, 7), dtype=np.float32)

    npz_path = save_predictions_npz(
        tmp_path / "preds.npz",
        ["0001-citrus-clean", "0002-revolution-gaussian"],
        [pred_citrus, pred_rev],
    )
    jsonl_path = tmp_path / "preds.jsonl"
    jsonl_path.write_text(
        json.dumps({"shape_id": "0001-citrus-clean", "planes": pred_citrus.tolist()})
        + "\n"
        + json.dumps({"shape_id": "0002-revolution-gaussian", "planes": []})
        + "\n",
        encoding="utf-8",
    )

    loaded_npz = load_external_predictions(npz_path)
    loaded_jsonl = load_external_predictions(jsonl_path)
    assert np.allclose(loaded_npz["0001-citrus-clean"], loaded_jsonl["0001-citrus-clean"])
    assert loaded_jsonl["0002-revolution-gaussian"].shape == (0, 7)

    out_npz = tmp_path / "out_npz"
    out_jsonl = tmp_path / "out_jsonl"
    csv_path = tmp_path / "evaluations.csv"

    rc1 = evaluate_cli_main(
        [
            "--model-type",
            "external",
            "--predictions",
            str(npz_path),
            "--dataset",
            str(h5_path),
            "--output-dir",
            str(out_npz),
            "--append-csv",
            str(csv_path),
            "--save-predictions",
            "--save-per-shape",
            "--quiet",
        ]
    )
    rc2 = evaluate_cli_main(
        [
            "--model-type",
            "external",
            "--predictions",
            str(jsonl_path),
            "--dataset",
            str(h5_path),
            "--output-dir",
            str(out_jsonl),
            "--append-csv",
            str(csv_path),
            "--quiet",
        ]
    )
    assert rc1 == 0 and rc2 == 0

    s1 = json.loads((out_npz / "summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((out_jsonl / "summary.json").read_text(encoding="utf-8"))
    assert s1["metrics"] == s2["metrics"]

    # Check exact values: citrus has 1/2 TP -> AP_Sym=1.0, AP_Std=0.5; rev has K=0, P=0 -> 1.0
    assert math.isclose(s1["metrics"]["all"]["mAP_symmetria"], 1.0, abs_tol=1e-6)
    assert math.isclose(s1["metrics"]["all"]["mAP_standard"], 0.75, abs_tol=1e-6)
    assert math.isclose(s1["metrics"]["filtered"]["mAP_symmetria"], 1.0, abs_tol=1e-6)
    assert math.isclose(s1["metrics"]["filtered"]["mAP_standard"], 0.5, abs_tol=1e-6)

    assert (out_npz / "predictions.npz").exists()
    assert (out_npz / "per_shape.csv").exists()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert float(rows[0]["filtered_mAP_standard"]) == pytest.approx(0.5)

    # Round-trip saved predictions back through external adapter
    rt_res = evaluate_external_predictions(
        out_npz / "predictions.npz", h5_path, eval_kwargs={}, show_progress=False
    )
    assert len(rt_res.records) == 2


# ---------------------------------------------------------------------------
# 8. Model adapters & auto-detection (DenseSymmetryNet & PointNetGlobal)
# ---------------------------------------------------------------------------


def test_pointnet_global_and_dense_adapters_with_autodetect(work_dir: Path) -> None:
    """Verify auto-detection and batched evaluation for both Lightning model families."""
    from src.metrics.adapters import detect_checkpoint_model_type
    from src.model.LightningSantelicesPointNet import LightningSantelicesPointNet
    from src.model.LightningSymmetryModel import LightningSymmetryModel

    rng = np.random.default_rng(11)
    h5_path = work_dir / "tiny_models.h5"
    with h5py.File(h5_path, "w") as f:
        for i in range(4):
            g = f.create_group(f"{i:04d}-citrus-clean")
            g.create_dataset(
                "points", data=rng.uniform(-1.0, 1.0, size=(64, 3)).astype(np.float32)
            )
            g.create_dataset(
                "planar_symmetries",
                data=np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )

    # 1) Save minimal LightningSantelicesPointNet checkpoint and test auto-detect + CLI
    pn_model = LightningSantelicesPointNet(amount_of_plane_normals_predicted=4)
    pn_ckpt = work_dir / "pn_global.ckpt"
    torch.save(
        {
            "state_dict": pn_model.state_dict(),
            "hyper_parameters": dict(pn_model.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        pn_ckpt,
    )
    assert detect_checkpoint_model_type(pn_ckpt) == "pointnet_global"

    pn_out = work_dir / "pn_out"
    rc = evaluate_cli_main(
        [
            "--checkpoint",
            str(pn_ckpt),
            "--dataset",
            str(h5_path),
            "--output-dir",
            str(pn_out),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--save-predictions",
            "--quiet",
        ]
    )
    assert rc == 0
    pn_summary = json.loads((pn_out / "summary.json").read_text(encoding="utf-8"))
    assert pn_summary["model_type"] == "pointnet_global"
    assert pn_summary["metrics"]["all"]["count"] == 4
    assert pn_summary["cost"]["num_params_total"] > 0

    # 2) Save minimal DenseSymmetryNet (PointNetDense) checkpoint and test auto-detect + CLI
    dense_model = LightningSymmetryModel(
        encoder_type="PointNetDense",
        amount_of_plane_normals_predicted=4,
        hidden_dim=32,
        num_oa_layers=2,
    )
    dense_ckpt = work_dir / "dense.ckpt"
    torch.save(
        {
            "state_dict": dense_model.state_dict(),
            "hyper_parameters": dict(dense_model.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        dense_ckpt,
    )
    assert detect_checkpoint_model_type(dense_ckpt) == "dense"

    dense_out = work_dir / "dense_out"
    rc2 = evaluate_cli_main(
        [
            "--checkpoint",
            str(dense_ckpt),
            "--dataset",
            str(h5_path),
            "--output-dir",
            str(dense_out),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--post-conf-threshold",
            "0.5",
            "--quiet",
        ]
    )
    assert rc2 == 0
    dense_summary = json.loads((dense_out / "summary.json").read_text(encoding="utf-8"))
    assert dense_summary["model_type"] == "dense"
    assert dense_summary["metrics"]["all"]["count"] == 4
    assert dense_summary["cost"]["num_params_total"] > 0
    assert dense_summary["traceability"]["checkpoint_sha256"] is not None


# ---------------------------------------------------------------------------
# 9. Double-Check edge-case regressions
# ---------------------------------------------------------------------------


def test_pr11_floating_point_boundaries_and_k0_exclusion() -> None:
    """PR-11 matches exact rational thresholds (e.g. 3/5 == 0.6) and ignores K=0 shapes."""
    from src.metrics.core import interpolate_pr_curve_11pt

    for k in range(1, 21):
        for rel in range(1, k + 1):
            pr = interpolate_pr_curve_11pt([rel / k], [1.0])
            for i in range(11):
                expected = 1.0 if (10 * rel >= i * k) else 0.0
                assert pr[i] == expected, f"Mismatch at K={k}, rel={rel}, bin={i}"

    pts = _unit_cube_points()
    r_k1 = evaluate_shape(
        pts,
        np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99]]),
        np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        shape_id="001-citrus-clean",
    )
    r_k0 = evaluate_shape(
        pts, np.empty((0, 7)), np.empty((0, 6)), shape_id="002-revolution-clean"
    )
    agg = aggregate_group([r_k1, r_k0])
    assert agg["pr_curve_11pt"]["precision"] == [1.0] * 11


def test_double_check_input_validation_and_zero_normals(work_dir: Path) -> None:
    """Reject bad shapes/offsets/duplicates/schemas and handle NaN/Inf/zero normals cleanly."""
    from src.metrics.evaluate import append_evaluation_csv, infer_dataset_name

    pts = _unit_cube_points()

    # 1) Malformed gt_planes (6, 7) must raise ValueError instead of silently reshaping
    with pytest.raises(ValueError, match="gt_planes"):
        evaluate_shape(pts, np.empty((0, 7)), np.zeros((6, 7)))

    # 2) NaN/Inf in predictions produce zero RuntimeWarnings and finite metrics
    gt = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    dirty_preds = np.array(
        [
            [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99],
            [np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.98],
            [1.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.97],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95],
        ]
    )
    rec = evaluate_shape(pts, dirty_preds, gt, eval_conf_threshold=None)
    assert rec.tp == 1
    assert math.isfinite(rec.ap_standard)
    assert rec.shape_mae_deg == pytest.approx(0.0, abs=1e-7)

    # 3) Zero normals never cluster in Veronese backends (matches precomputed)
    zeros = np.zeros((20, 3), dtype=np.float32)
    confs = np.full((20,), 0.95, dtype=np.float32)
    for backend in ("veronese_ball_tree", "veronese_kd_tree", "precomputed"):
        out = consolidate_candidates_dbscan(
            zeros, confs, zeros, eps=0.015, min_samples=10, dbscan_backend=backend
        )
        assert out.shape == (0, 7)

    # 4) Malformed .npz offsets and duplicate shape_ids raise ValueError
    bad_offsets = work_dir / "bad_offsets.npz"
    np.savez(
        bad_offsets,
        shape_ids=np.asarray(["a", "b"], dtype=str),
        planes=np.zeros((2, 7), dtype=np.float32),
        offsets=np.asarray([0, 5, 1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="Malformed offsets"):
        load_external_predictions(bad_offsets)

    dup_jsonl = work_dir / "dup.jsonl"
    dup_jsonl.write_text(
        '{"shape_id": "a", "planes": []}\n{"shape_id": "a", "planes": []}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate shape_id"):
        load_external_predictions(dup_jsonl)

    # 5) Relative test.h5 resolves non-empty dataset name
    assert infer_dataset_name(Path("test.h5")) != ""

    # 6) Mismatched CSV header raises ValueError instead of corrupting file
    bad_csv = work_dir / "bad.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV schema mismatch"):
        append_evaluation_csv(bad_csv, {"col_a": 1})


def test_auto_postprocess_selects_none_for_global_and_query_heads(work_dir: Path) -> None:
    """--postprocess auto must pick 'none' for head_type='global'/'query_attn' and 'dbscan' for 'dense'."""
    from src.metrics.adapters import inspect_checkpoint_metadata
    from src.model.LightningSymmetryModel import LightningSymmetryModel

    rng = np.random.default_rng(19)
    h5_path = work_dir / "modular_heads.h5"
    with h5py.File(h5_path, "w") as f:
        for i in range(3):
            g = f.create_group(f"{i:04d}-citrus-clean")
            g.create_dataset(
                "points", data=rng.uniform(-1.0, 1.0, size=(64, 3)).astype(np.float32)
            )
            g.create_dataset(
                "planar_symmetries",
                data=np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )

    for head_type, expected_pp in (("dense", "dbscan"), ("global", "none"), ("query_attn", "none")):
        model = LightningSymmetryModel(
            encoder_type="PointNetDense",
            head_type=head_type,
            amount_of_plane_normals_predicted=4,
            hidden_dim=32,
            num_oa_layers=2,
            query_head_dim=32,
            query_head_heads=4,
            query_head_layers=1,
        )
        ckpt_path = work_dir / f"model_{head_type}.ckpt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": "2.0.0",
            },
            ckpt_path,
        )
        assert inspect_checkpoint_metadata(ckpt_path) == ("dense", head_type)

        out_dir = work_dir / f"out_{head_type}"
        rc = evaluate_cli_main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--dataset",
                str(h5_path),
                "--output-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--batch-size",
                "2",
                "--workers",
                "0",
                "--post-conf-threshold",
                "0.0",
                "--quiet",
            ]
        )
        assert rc == 0
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["postprocess_params"]["mode"] == expected_pp


# ---------------------------------------------------------------------------
# 10. slot_agg_nms fast post-processing tests
# ---------------------------------------------------------------------------


def test_slot_agg_nms_antipodal_min_votes_nms_and_safety() -> None:
    """slot_agg_nms aligns antipodal votes, enforces min_votes, deduplicates via NMS, and filters NaN/zero."""
    rng = np.random.default_rng(77)

    # Slot 0: 20 votes around +X / -X with peak conf 0.99
    s0_n = np.tile([1.0, 0.0, 0.0], (20, 1)) + rng.normal(scale=0.003, size=(20, 3))
    s0_n[:10] *= -1.0
    s0_n /= np.linalg.norm(s0_n, axis=1, keepdims=True)
    s0_c = np.full(20, 0.95, dtype=np.float32)
    s0_c[0] = 0.99
    s0_p = np.zeros((20, 3), dtype=np.float32)
    s0_s = np.full(20, 0, dtype=np.int32)

    # Slot 1: 20 votes duplicating -X (antipodal duplicate of Slot 0) with lower peak conf 0.94
    s1_n = np.tile([-1.0, 0.0, 0.0], (20, 1)) + rng.normal(scale=0.003, size=(20, 3))
    s1_n /= np.linalg.norm(s1_n, axis=1, keepdims=True)
    s1_c = np.full(20, 0.94, dtype=np.float32)
    s1_p = np.zeros((20, 3), dtype=np.float32)
    s1_s = np.full(20, 1, dtype=np.int32)

    # Slot 2: 15 votes around +Y with peak conf 0.97 -> distinct plane, should survive
    s2_n = np.tile([0.0, 1.0, 0.0], (15, 1)) + rng.normal(scale=0.003, size=(15, 3))
    s2_n /= np.linalg.norm(s2_n, axis=1, keepdims=True)
    s2_c = np.full(15, 0.97, dtype=np.float32)
    s2_p = np.zeros((15, 3), dtype=np.float32)
    s2_s = np.full(15, 2, dtype=np.int32)

    # Slot 3: only 5 votes around +Z (< min_votes=10) -> must be dropped
    s3_n = np.tile([0.0, 0.0, 1.0], (5, 1))
    s3_c = np.full(5, 0.98, dtype=np.float32)
    s3_p = np.zeros((5, 3), dtype=np.float32)
    s3_s = np.full(5, 3, dtype=np.int32)

    # Slot 4: 12 corrupted rows (zeros / NaN) -> must be dropped without warnings
    s4_n = np.zeros((12, 3), dtype=np.float32)
    s4_n[0, 0] = np.nan
    s4_c = np.full(12, 0.99, dtype=np.float32)
    s4_p = np.zeros((12, 3), dtype=np.float32)
    s4_s = np.full(12, 4, dtype=np.int32)

    normals = np.vstack([s0_n, s1_n, s2_n, s3_n, s4_n]).astype(np.float32)
    confs = np.concatenate([s0_c, s1_c, s2_c, s3_c, s4_c]).astype(np.float32)
    centers = np.vstack([s0_p, s1_p, s2_p, s3_p, s4_p]).astype(np.float32)
    slots = np.concatenate([s0_s, s1_s, s2_s, s3_s, s4_s]).astype(np.int32)

    for rep in ("mean", "max_conf", "medoid"):
        out = consolidate_candidates_slot_agg_nms(
            normals,
            confs,
            centers,
            slots,
            min_votes=10,
            nms_eps=0.015,
            cluster_rep=rep,
        )
        assert out.shape == (2, 7)
        if rep in ("mean", "max_conf"):
            # Slot 0 has peak conf 0.99 (X-axis), Slot 2 has 0.97 (Y-axis)
            assert abs(out[0, 0]) > 0.999
            assert abs(out[1, 1]) > 0.999
            assert math.isclose(float(out[0, 6]), 0.99, abs_tol=1e-5)
            assert math.isclose(float(out[1, 6]), 0.97, abs_tol=1e-5)
        else:
            # In medoid mode, Slot 2 (all 0.97, Y-axis) outranks Slot 0's medoid (0.95, X-axis)
            assert abs(out[0, 1]) > 0.999
            assert abs(out[1, 0]) > 0.999


def test_slot_agg_nms_parallel_parity_and_cli(work_dir: Path) -> None:
    """Verify sequential==parallel parity, missing-slots error, and CLI end-to-end for slot_agg_nms."""
    from src.model.LightningSymmetryModel import LightningSymmetryModel

    rng = np.random.default_rng(101)
    pts = _unit_cube_points()
    gt = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    post_kwargs = PostprocessConfig(mode="slot_agg_nms", cluster_rep="mean").to_dict()
    eval_kwargs = {
        "angle_threshold_deg": 1.0,
        "epsilon_rate": 0.01,
        "eval_conf_threshold": 0.9,
        "matching_mode": "closest",
    }

    # Missing slots in 11-tuple must raise ValueError
    with pytest.raises(ValueError, match="valid_slots"):
        process_dense_shape_task(
            (
                "0000-citrus-clean",
                "citrus",
                "clean",
                pts,
                gt,
                np.ones((15, 3), dtype=np.float32),
                np.full(15, 0.95, dtype=np.float32),
                np.zeros((15, 3), dtype=np.float32),
                post_kwargs,
                eval_kwargs,
                True,
            )
        )

    payloads = []
    for i in range(8):
        n = np.tile([1.0, 0.0, 0.0], (20, 1)) + rng.normal(scale=0.003, size=(20, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        c = rng.uniform(0.91, 0.99, size=(20,)).astype(np.float32)
        p = np.zeros((20, 3), dtype=np.float32)
        sl = np.zeros((20,), dtype=np.int32)
        payloads.append(
            (
                f"{i:04d}-citrus-clean",
                "citrus",
                "clean",
                pts,
                gt,
                n.astype(np.float32),
                c,
                p,
                post_kwargs,
                eval_kwargs,
                True,
                sl,
            )
        )

    seq_out = [process_dense_shape_task(p) for p in payloads]
    with ProcessPoolExecutor(max_workers=2, initializer=init_cpu_worker) as pool:
        futs = [
            pool.submit(process_dense_chunk_task, payloads[i : i + 4])
            for i in range(0, len(payloads), 4)
        ]
        par_out = [item for fut in futs for item in fut.result()]

    for (r_s, p_s, *_), (r_p, p_p, *_) in zip(seq_out, par_out):
        assert r_s == r_p
        assert np.array_equal(p_s, p_p)

    # CLI end-to-end with --postprocess slot_agg_nms (auto cluster_rep -> mean)
    h5_path = work_dir / "slot_cli.h5"
    with h5py.File(h5_path, "w") as f:
        for i in range(4):
            g = f.create_group(f"{i:04d}-citrus-clean")
            g.create_dataset(
                "points", data=rng.uniform(-1.0, 1.0, size=(64, 3)).astype(np.float32)
            )
            g.create_dataset(
                "planar_symmetries",
                data=np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )

    model = LightningSymmetryModel(
        encoder_type="PointNetDense",
        head_type="dense",
        amount_of_plane_normals_predicted=4,
        hidden_dim=32,
        num_oa_layers=2,
    )
    ckpt_path = work_dir / "dense_slot.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.0.0",
        },
        ckpt_path,
    )

    out_auto = work_dir / "out_slot_auto"
    rc = evaluate_cli_main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--dataset",
            str(h5_path),
            "--output-dir",
            str(out_auto),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--postprocess",
            "slot_agg_nms",
            "--post-conf-threshold",
            "0.0",
            "--quiet",
        ]
    )
    assert rc == 0
    s_auto = json.loads((out_auto / "summary.json").read_text(encoding="utf-8"))
    assert s_auto["postprocess_params"]["mode"] == "slot_agg_nms"
    assert s_auto["postprocess_params"]["cluster_rep"] == "mean"

    out_explicit = work_dir / "out_slot_maxconf"
    rc2 = evaluate_cli_main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--dataset",
            str(h5_path),
            "--output-dir",
            str(out_explicit),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--postprocess",
            "slot_agg_nms",
            "--cluster-rep",
            "max_conf",
            "--post-conf-threshold",
            "0.0",
            "--quiet",
        ]
    )
    assert rc2 == 0
    s_exp = json.loads((out_explicit / "summary.json").read_text(encoding="utf-8"))
    assert s_exp["postprocess_params"]["mode"] == "slot_agg_nms"
    assert s_exp["postprocess_params"]["cluster_rep"] == "max_conf"
