"""Copia a git los artefactos livianos de cada corrida de entrenamiento.

``logs/`` esta ignorado por git (checkpoints pesados). Este script replica, para
cada corrida bajo ``logs/<raiz>/``, solo los archivos pequenos que permiten
reconstruir y auditar el entrenamiento:

- ``metrics.csv``          curva por epoca (train/val loss, lr, tiempo, VRAM)
- ``config_resolved.yaml`` configuracion exacta usada
- ``run_meta.json``        host, GPU, commit, semilla, tiempos
- ``status.json``          estado final de la corrida
- ``SHA256SUMS``           huellas de los checkpoints (que NO se versionan)
- ``git_diff.patch``       cambios sin commit si la corrida se lanzo con el arbol sucio

Destino: ``resultados_entrenamiento/<raiz>/<exp>/seed_<n>/``. Los ``.log``,
checkpoints y predicciones no se copian. Es idempotente: solo reescribe si el
contenido cambio.

Uso:
    python scripts/archive_training_logs.py                 # paper_relela + paper_colab + paper_cenia
    python scripts/archive_training_logs.py --roots paper_relela --dry-run
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEEP = ("metrics.csv", "config_resolved.yaml", "run_meta.json", "status.json", "SHA256SUMS", "git_diff.patch")
SKIP_DIRS = {"eval", "checkpoints", ".recovery_staging"}
DEFAULT_ROOTS = ("paper_relela", "paper_colab", "paper_cenia")
MAX_BYTES = 2_000_000  # salvaguarda: nada pesado entra a git


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name not in KEEP:
            continue
        parts = path.relative_to(root).parts
        # `_preventivo_<fecha>/`: copias de corridas vivas, no resultados
        if SKIP_DIRS.intersection(parts) or parts[0].startswith("_"):
            continue
        yield path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=list(DEFAULT_ROOTS), help="subcarpetas de logs/")
    parser.add_argument("--dest", default="resultados_entrenamiento")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    copied = unchanged = skipped = 0
    for name in args.roots:
        root = REPO / "logs" / name
        if not root.is_dir():
            print(f"[skip] no existe {root}")
            continue
        for src in iter_files(root):
            if src.stat().st_size > MAX_BYTES:
                print(f"[skip] demasiado grande: {src}")
                skipped += 1
                continue
            dst = REPO / args.dest / name / src.relative_to(root)
            if dst.exists() and filecmp.cmp(src, dst, shallow=False):
                unchanged += 1
                continue
            print(f"[copy] {src.relative_to(REPO)} -> {dst.relative_to(REPO)}")
            copied += 1
            if not args.dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    print(f"copiados={copied} sin_cambios={unchanged} omitidos={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
