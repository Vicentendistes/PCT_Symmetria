"""Unit tests for deterministic ScanObject_Symmetry_Final preprocessing."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from src.metrics.core import parse_shape_metadata
from utils.preprocess_scanobject import (
    extract_foreground_mask,
    load_scanobject_bin,
    parse_scanobject_sym_file,
    preprocess_scanobject,
    verify_h5_geometry,
)


@pytest.fixture
def work_dir() -> Path:
    with tempfile.TemporaryDirectory(prefix="scanobj_preproc_test_") as d:
        yield Path(d)


def _make_symmetric_scan_bin(
    path: Path,
    *,
    n_fg: int = 80,
    n_bg: int = 40,
    fg_id: int = 9001,
    seed: int = 7,
) -> tuple[np.ndarray, float]:
    """Create a synthetic ScanObjectNN .bin where FG points are exact X=0 reflection-symmetric."""
    rng = np.random.default_rng(seed)
    half = n_fg // 2
    # Create exact X=0 symmetric pairs shifted by offset (0.3, -0.2, 0.1)
    offset = np.array([0.3, -0.2, 0.1], dtype=np.float32)
    pos_x = rng.uniform(0.05, 0.5, size=(half, 1)).astype(np.float32)
    yz = rng.uniform(-0.4, 0.4, size=(half, 2)).astype(np.float32)
    fg_right = np.hstack([pos_x, yz]) + offset
    fg_left = np.hstack([-pos_x, yz]) + offset
    fg_xyz = np.vstack([fg_right, fg_left])

    bg_xyz = rng.uniform(-1.5, 1.5, size=(n_bg, 3)).astype(np.float32)

    n_total = fg_xyz.shape[0] + n_bg
    arr = np.zeros((n_total, 11), dtype=np.float32)
    arr[: fg_xyz.shape[0], 0:3] = fg_xyz
    arr[: fg_xyz.shape[0], 9] = float(fg_id)
    arr[: fg_xyz.shape[0], 10] = 5.0
    arr[fg_xyz.shape[0] :, 0:3] = bg_xyz
    arr[fg_xyz.shape[0] :, 9] = 100.0
    arr[fg_xyz.shape[0] :, 10] = 2.0

    flat = np.concatenate([[np.float32(n_total)], arr.reshape(-1)]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat.tofile(path)
    return offset, round(fg_xyz.shape[0] / float(n_total), 4)


def test_bin_mask_sym_parsing_and_end_to_end_reproducibility(work_dir: Path) -> None:
    ds_root = work_dir / "ScanObject_Symmetry_Final"
    bin_path = ds_root / "dataset" / "chair" / "001_00001.bin"
    offset, cov = _make_symmetric_scan_bin(bin_path, n_fg=80, n_bg=40, fg_id=9001)

    sym_path = bin_path.with_name("001_00001-sym.txt")
    # 7-float plane line (nx, ny, nz, px, py, pz, score) with non-unit normal
    sym_path.write_text(
        f"1\nplane 2.0 0.0 0.0 {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f} 0.945\n",
        encoding="utf-8",
    )
    (ds_root / "eval_subset_meta.json").write_text(
        json.dumps(
            {
                "001_00001": {
                    "class": "chair",
                    "difficulty": "medium",
                    "coverage": cov,
                    "chamfer": 0.01,
                    "n_planes": 1,
                }
            }
        ),
        encoding="utf-8",
    )

    arr = load_scanobject_bin(bin_path)
    assert arr.shape == (120, 11)
    fg_mask, fg_id = extract_foreground_mask(arr, cov)
    assert fg_id == 9001
    assert int(fg_mask.sum()) == 80

    p_sym, _, _, scores = parse_scanobject_sym_file(sym_path)
    assert p_sym.shape == (1, 6)
    assert np.allclose(p_sym[0, 0:3], [1.0, 0.0, 0.0], atol=1e-6)
    assert float(scores[0]) == pytest.approx(0.945, abs=1e-5)

    # Run twice with same seed -> bit-for-bit identical HDF5 arrays
    out1 = work_dir / "out1.h5"
    out2 = work_dir / "out2.h5"
    preprocess_scanobject(
        ds_root, out1, mode="obj_only", num_points=64, seed=42, device_str="cpu", show_progress=False
    )
    preprocess_scanobject(
        ds_root, out2, mode="obj_only", num_points=64, seed=42, device_str="cpu", show_progress=False
    )

    with h5py.File(out1, "r") as f1, h5py.File(out2, "r") as f2:
        assert list(f1.keys()) == ["001_00001-chair-medium"]
        assert parse_shape_metadata("001_00001-chair-medium") == ("chair", "medium")
        pts1 = f1["001_00001-chair-medium"]["points"][:]
        pts2 = f2["001_00001-chair-medium"]["points"][:]
        pl1 = f1["001_00001-chair-medium"]["planar_symmetries"][:]
        assert pts1.shape == (64, 3)
        assert pl1.shape == (1, 6)
        assert np.array_equal(pts1, pts2)
        assert f1["001_00001-chair-medium"].attrs["difficulty"] == "medium"
        assert f1["001_00001-chair-medium"].attrs["fg_instance_id"] == 9001

    geo = verify_h5_geometry(out1)
    assert geo["n_shapes"] == 1
    assert geo["n_planes"] == 1
    assert geo["max_centroid_norm"] < 1e-5
    assert 0.9999 <= geo["radius_min"] <= geo["radius_max"] <= 1.0001
    assert geo["ratio_wrong_over_gt_median"] > 2.0

    # Also verify with_bg mode works cleanly
    out_bg = work_dir / "out_bg.h5"
    preprocess_scanobject(
        ds_root, out_bg, mode="with_bg", num_points=64, seed=42, device_str="cpu", show_progress=False
    )
    with h5py.File(out_bg, "r") as fbg:
        assert fbg["001_00001-chair-medium"]["points"].shape == (64, 3)
        assert fbg.attrs["mode"] == "with_bg"
