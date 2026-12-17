"""Tests del split estratificado de ShapeNet-850 (3 folds de test disjuntos)."""

from __future__ import annotations

from pathlib import Path

import tempfile

import h5py
import numpy as np
import pytest

from src.dataset.SymDataset import SymDataset
from utils.split_shapenet import (
    DEFAULT_INPUT,
    SPLITS,
    make_folds,
    read_strata,
    split_shapenet,
    validate_folds,
    verify_on_disk,
)

# Distribución sintética con la misma forma que ShapeNet-850 (K=1 dominante, K=3 muy raro), escalada x1/5.
K_COUNTS = {1: 138, 2: 30, 3: 2}


def _make_source(path: Path) -> dict[str, int]:
    rng = np.random.default_rng(0)
    strata: dict[str, int] = {}
    with h5py.File(path, "w") as f:
        i = 0
        for k, n in K_COUNTS.items():
            for _ in range(n):
                sid = f"{rng.integers(0, 2**63):016x}{i:04d}"  # ids hex sin guiones, como ShapeNet real
                g = f.create_group(sid)
                g.create_dataset("points", data=rng.normal(size=(32, 3)).astype(np.float32))
                g.create_dataset("planar_symmetries", data=rng.normal(size=(k, 6)).astype(np.float32))
                g.create_dataset("axis_continue_symmetries", data=np.array([], dtype=np.float64))
                g.create_dataset("axis_discrete_symmetries", data=np.array([], dtype=np.float64))
                g.attrs["tag"] = f"k{k}"
                strata[sid] = k
                i += 1
    return strata


@pytest.fixture(scope="module")
def src_h5() -> tuple[Path, dict[str, int]]:
    with tempfile.TemporaryDirectory(prefix="split_shapenet_src_") as d:
        p = Path(d) / "shapenet.h5"
        yield p, _make_source(p)


@pytest.fixture
def work_dir() -> Path:
    with tempfile.TemporaryDirectory(prefix="split_shapenet_out_") as d:
        yield Path(d)


def test_read_strata_counts_planes(src_h5) -> None:
    path, strata = src_h5
    assert read_strata(path) == dict(sorted(strata.items()))


def test_folds_are_disjoint_cover_all_and_balanced(src_h5) -> None:
    _, strata = src_h5
    folds = make_folds(strata, n_folds=3, seed=42, valid_frac=0.15)
    validate_folds(folds, sorted(strata))  # 0 leakage, tests disjuntos, cobertura 100 %
    n = len(strata)
    test_sizes = [len(f["test"]) for f in folds]
    assert sum(test_sizes) == n
    assert max(test_sizes) - min(test_sizes) <= 1
    for f in folds:
        rest = n - len(f["test"])
        assert len(f["valid"]) == round(0.15 * rest)
        assert len(f["train"]) == rest - len(f["valid"])


def test_folds_are_stratified_by_k(src_h5) -> None:
    _, strata = src_h5
    folds = make_folds(strata, n_folds=3, seed=42, valid_frac=0.15)
    for k, total in K_COUNTS.items():
        per_fold_test = [sum(1 for s in f["test"] if strata[s] == k) for f in folds]
        assert sum(per_fold_test) == total
        assert max(per_fold_test) - min(per_fold_test) <= 1
        for f in folds:
            rest_k = sum(1 for s in f["train"] + f["valid"] if strata[s] == k)
            valid_k = sum(1 for s in f["valid"] if strata[s] == k)
            assert abs(valid_k - 0.15 * rest_k) <= 1.0  # proporcional al estrato


def test_make_folds_is_reproducible_and_seed_sensitive(src_h5) -> None:
    _, strata = src_h5
    a = make_folds(strata, seed=42)
    b = make_folds(strata, seed=42)
    c = make_folds(strata, seed=7)
    assert a == b
    assert a != c


def test_validate_folds_detects_leakage(src_h5) -> None:
    _, strata = src_h5
    ids = sorted(strata)
    folds = make_folds(strata)
    bad = [{s: list(v) for s, v in f.items()} for f in folds]
    bad[0]["valid"].append(bad[0]["train"][0])  # leakage train/valid
    with pytest.raises(AssertionError):
        validate_folds(bad, ids)
    bad = [{s: list(v) for s, v in f.items()} for f in folds]
    bad[1]["test"] = list(bad[0]["test"])  # tests solapados
    with pytest.raises(AssertionError):
        validate_folds(bad, ids)


def test_split_shapenet_writes_compatible_h5(src_h5, work_dir: Path) -> None:
    src_path, strata = src_h5
    out = work_dir / "folds"
    manifest = split_shapenet(src_path, out, n_folds=3, seed=42, valid_frac=0.15)
    assert manifest["n_shapes"] == len(strata)
    sizes = verify_on_disk(out, 3, expected_total=len(strata))
    assert sum(s["test"] for s in sizes.values()) == len(strata)

    # Grupos y atributos copiados exactamente (puntos, simetrías y attrs por figura)
    with h5py.File(src_path, "r") as src, h5py.File(out / "fold_1" / "train.h5", "r") as dst:
        assert dst.attrs["fold"] == 1 and dst.attrs["split"] == "train" and dst.attrs["seed"] == 42
        for sid in list(dst.keys())[:10]:
            assert set(dst[sid].keys()) == set(src[sid].keys())
            for name in src[sid]:
                assert dst[sid][name].dtype == src[sid][name].dtype
                np.testing.assert_array_equal(dst[sid][name][:], src[sid][name][:])
            assert dict(dst[sid].attrs) == dict(src[sid].attrs)

    # SymDataset los lee sin errores y con el tamaño esperado
    for i in range(3):
        for split in SPLITS:
            ds = SymDataset(str(out / f"fold_{i}" / f"{split}.h5"), preload_ram=True)
            assert len(ds) == sizes[f"fold_{i}"][split]


@pytest.mark.skipif(not DEFAULT_INPUT.is_file(), reason="data/ShapeNet_Symmetry_850-preproc no disponible")
def test_real_shapenet_850_folds_in_memory() -> None:
    strata = read_strata(DEFAULT_INPUT)
    assert len(strata) == 850
    folds = make_folds(strata, n_folds=3, seed=42, valid_frac=0.15)
    validate_folds(folds, sorted(strata))
    assert sorted(len(f["test"]) for f in folds) == [283, 283, 284]
    for f in folds:
        assert len(f["valid"]) == 85
        assert len(f["train"]) + len(f["valid"]) + len(f["test"]) == 850
