"""Split estratificado y reproducible de ShapeNet-850 en 3 folds de test disjuntos.

Entrada : ``data/ShapeNet_Symmetry_850-preproc/shapenet.h5`` (un grupo HDF5 por figura, sin atributos
          de raíz; datasets ``points``, ``planar_symmetries``, ``axis_continue_symmetries``,
          ``axis_discrete_symmetries``).
Salida  : ``data/ShapeNet_Symmetry_850-folds/fold_{0,1,2}/{train,valid,test}.h5`` + ``folds_manifest.json``.

Protocolo (semilla 42 por defecto):
  1. Se calcula ``K`` = número de planos de simetría de cada figura (estrato).
  2. Los 3 ``test`` son una partición exacta de las 850 figuras, estratificada por ``K``
     (cada estrato se baraja con ``numpy.random.default_rng(seed)`` y se reparte round-robin con un
     contador global, de modo que los tamaños difieren a lo más en 1: 283/283/284).
  3. Del resto de cada fold se separa ``valid`` (15 % por defecto, estratificado por ``K`` con el método
     del mayor resto); lo demás es ``train``.
  4. Cada grupo se copia tal cual (``h5py.Group.copy``: datasets, dtypes y atributos idénticos), por lo
     que los archivos son compatibles con ``SymDataset`` y ``src.metrics.evaluate``.

No usa ``sklearn`` a propósito: el reparto depende sólo de ``numpy`` y es estable entre versiones.

Uso:
    python utils/split_shapenet.py [--input ...] [--output-dir ...] [--seed 42] [--n-folds 3] [--valid-frac 0.15]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "ShapeNet_Symmetry_850-preproc" / "shapenet.h5"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "ShapeNet_Symmetry_850-folds"
SPLITS = ("train", "valid", "test")


# ---------------------------------------------------------------------------
# Lectura de estratos
# ---------------------------------------------------------------------------


def count_planes(group: h5py.Group) -> int:
    """Número de planos de simetría ``K`` de una figura (0 si el dataset está vacío)."""
    if "planar_symmetries" not in group:
        return 0
    arr = np.asarray(group["planar_symmetries"][:])
    return int(arr.reshape(-1, 6).shape[0]) if arr.size > 0 else 0


def read_strata(h5_path: Path) -> dict[str, int]:
    """Devuelve ``{shape_id: K}`` para todas las figuras del HDF5 (orden alfabético)."""
    with h5py.File(h5_path, "r") as f:
        return {sid: count_planes(f[sid]) for sid in sorted(f.keys())}


# ---------------------------------------------------------------------------
# Particionado (puro, sin I/O)
# ---------------------------------------------------------------------------


def _group_by_k(strata: Mapping[str, int]) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = {}
    for sid in sorted(strata):
        groups.setdefault(int(strata[sid]), []).append(sid)
    return groups


def assign_test_folds(strata: Mapping[str, int], n_folds: int, seed: int) -> list[list[str]]:
    """Particiona todas las figuras en ``n_folds`` conjuntos de test disjuntos, estratificados por ``K``."""
    if n_folds < 2:
        raise ValueError("n_folds debe ser >= 2")
    rng = np.random.default_rng(seed)
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    counter = 0  # contador global: equilibra tamaños entre estratos pequeños (p. ej. K=3 con 6 figuras)
    groups = _group_by_k(strata)
    for k in sorted(groups):
        members = list(groups[k])
        order = rng.permutation(len(members))
        for idx in order:
            folds[counter % n_folds].append(members[int(idx)])
            counter += 1
    return [sorted(f) for f in folds]


def _largest_remainder(sizes: Sequence[int], total: int) -> list[int]:
    """Reparte ``total`` unidades proporcionalmente a ``sizes`` (mayor resto, desempate por índice)."""
    n = sum(sizes)
    if n == 0:
        return [0] * len(sizes)
    quotas = [total * s / n for s in sizes]
    base = [int(np.floor(q)) for q in quotas]
    remaining = total - sum(base)
    order = sorted(range(len(sizes)), key=lambda i: (-(quotas[i] - base[i]), i))
    for i in order[:remaining]:
        base[i] += 1
    return [min(b, s) for b, s in zip(base, sizes)]


def split_train_valid(
    ids: Sequence[str],
    strata: Mapping[str, int],
    valid_frac: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Separa ``valid`` (``round(valid_frac * N)`` figuras) del resto, estratificado por ``K``."""
    if not 0.0 < valid_frac < 1.0:
        raise ValueError("valid_frac debe estar en (0, 1)")
    rng = np.random.default_rng(seed)
    groups = _group_by_k({sid: strata[sid] for sid in ids})
    ks = sorted(groups)
    n_valid_total = int(round(valid_frac * len(ids)))
    quotas = _largest_remainder([len(groups[k]) for k in ks], n_valid_total)
    valid: list[str] = []
    train: list[str] = []
    for k, q in zip(ks, quotas):
        members = groups[k]
        order = rng.permutation(len(members))
        shuffled = [members[int(i)] for i in order]
        valid.extend(shuffled[:q])
        train.extend(shuffled[q:])
    return sorted(train), sorted(valid)


def make_folds(
    strata: Mapping[str, int],
    *,
    n_folds: int = 3,
    seed: int = 42,
    valid_frac: float = 0.15,
) -> list[dict[str, list[str]]]:
    """Calcula ``[{train, valid, test}, ...]`` (listas de ``shape_id`` ordenadas) para cada fold."""
    tests = assign_test_folds(strata, n_folds, seed)
    folds: list[dict[str, list[str]]] = []
    for i, test_ids in enumerate(tests):
        test_set = set(test_ids)
        rest = [sid for sid in sorted(strata) if sid not in test_set]
        train_ids, valid_ids = split_train_valid(rest, strata, valid_frac, seed + 1000 * (i + 1))
        folds.append({"train": train_ids, "valid": valid_ids, "test": test_ids})
    return folds


def validate_folds(folds: Sequence[Mapping[str, Sequence[str]]], all_ids: Sequence[str]) -> None:
    """Lanza ``AssertionError`` si hay leakage dentro de un fold, solape entre tests o cobertura incompleta."""
    universe = set(all_ids)
    for i, fold in enumerate(folds):
        tr, va, te = (set(fold[s]) for s in SPLITS)
        assert not (tr & va), f"fold_{i}: overlap train/valid ({len(tr & va)})"
        assert not (tr & te), f"fold_{i}: overlap train/test ({len(tr & te)})"
        assert not (va & te), f"fold_{i}: overlap valid/test ({len(va & te)})"
        assert tr | va | te == universe, f"fold_{i}: train+valid+test no cubre el universo"
        assert len(tr) + len(va) + len(te) == len(universe), f"fold_{i}: ids duplicados"
    seen: set[str] = set()
    for i, fold in enumerate(folds):
        te = set(fold["test"])
        assert not (seen & te), f"overlap entre tests de folds (fold_{i})"
        seen |= te
    assert seen == universe, f"la unión de los tests cubre {len(seen)}/{len(universe)} figuras"


# ---------------------------------------------------------------------------
# Escritura HDF5
# ---------------------------------------------------------------------------


def write_split_h5(
    src: h5py.File,
    ids: Sequence[str],
    out_path: Path,
    *,
    attrs: Mapping[str, object] | None = None,
) -> None:
    """Copia los grupos ``ids`` de ``src`` a ``out_path`` (datasets y atributos idénticos)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as dst:
        for k, v in (attrs or {}).items():
            dst.attrs[k] = v
        for sid in sorted(ids):
            src.copy(src[sid], dst, name=sid)


def split_shapenet(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    n_folds: int = 3,
    seed: int = 42,
    valid_frac: float = 0.15,
) -> dict:
    """Genera los folds en disco, los verifica y devuelve el manifiesto (también escrito como JSON)."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    strata = read_strata(input_path)
    folds = make_folds(strata, n_folds=n_folds, seed=seed, valid_frac=valid_frac)
    validate_folds(folds, sorted(strata))

    with h5py.File(input_path, "r") as src:
        for i, fold in enumerate(folds):
            for split in SPLITS:
                write_split_h5(
                    src,
                    fold[split],
                    output_dir / f"fold_{i}" / f"{split}.h5",
                    attrs={
                        "dataset": "ShapeNet_Symmetry_850",
                        "fold": i,
                        "split": split,
                        "seed": seed,
                        "n_folds": n_folds,
                        "stratified_by": "n_planes",
                    },
                )

    k_values = sorted(set(strata.values()))
    manifest = {
        "source": str(input_path),
        "seed": seed,
        "n_folds": n_folds,
        "valid_frac": valid_frac,
        "n_shapes": len(strata),
        "k_counts_total": {str(k): sum(1 for v in strata.values() if v == k) for k in k_values},
        "folds": {
            f"fold_{i}": {
                split: {
                    "n": len(fold[split]),
                    "k_counts": {str(k): sum(1 for s in fold[split] if strata[s] == k) for k in k_values},
                    "shape_ids": list(fold[split]),
                }
                for split in SPLITS
            }
            for i, fold in enumerate(folds)
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "folds_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def verify_on_disk(output_dir: Path, n_folds: int = 3, expected_total: int | None = None) -> dict[str, dict[str, int]]:
    """Relee los HDF5 escritos y re-verifica 0 overlap y cobertura 100 %. Devuelve tamaños por fold/split."""
    ids: list[dict[str, list[str]]] = []
    sizes: dict[str, dict[str, int]] = {}
    for i in range(n_folds):
        fold: dict[str, list[str]] = {}
        for split in SPLITS:
            with h5py.File(Path(output_dir) / f"fold_{i}" / f"{split}.h5", "r") as f:
                fold[split] = sorted(f.keys())
        ids.append(fold)
        sizes[f"fold_{i}"] = {s: len(fold[s]) for s in SPLITS}
    universe = sorted(set().union(*(set(f["test"]) for f in ids)))
    if expected_total is not None:
        assert len(universe) == expected_total, f"unión de tests = {len(universe)} != {expected_total}"
    validate_folds(ids, universe)
    return sizes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-folds", type=int, default=3)
    p.add_argument("--valid-frac", type=float, default=0.15)
    args = p.parse_args(argv)

    manifest = split_shapenet(
        args.input, args.output_dir, n_folds=args.n_folds, seed=args.seed, valid_frac=args.valid_frac
    )
    sizes = verify_on_disk(args.output_dir, args.n_folds, expected_total=manifest["n_shapes"])
    print(f"Total figuras: {manifest['n_shapes']}  |  distribución K: {manifest['k_counts_total']}")
    for name, fold in manifest["folds"].items():
        parts = "  ".join(f"{s}={fold[s]['n']} (K={fold[s]['k_counts']})" for s in SPLITS)
        print(f"{name}: {parts}")
    n_test = sum(s["test"] for s in sizes.values())
    print(f"Verificación en disco OK: 0 overlap train/valid/test por fold, 0 overlap entre tests, "
          f"cobertura {n_test}/{manifest['n_shapes']}.")
    print(f"Salida: {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
