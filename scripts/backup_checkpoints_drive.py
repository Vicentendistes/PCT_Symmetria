"""Segunda copia de los checkpoints en Google Drive (herramienta del PC).

Sube cada ``*.ckpt`` de ``logs/<raiz>/`` a ``MyDrive/paper_checkpoints_backup/<raiz>/...``
con la misma ruta relativa, usando el CLI ``gws`` (OAuth con el permiso
``drive.file``). Es idempotente: si en Drive ya existe el archivo con el mismo
MD5, no lo vuelve a subir.

Escribe ``resultados_entrenamiento/checkpoint_backup_manifest.csv`` (versionado en
git) con ruta, tamano, SHA-256, MD5 e id de Drive de cada checkpoint, para poder
verificar cualquier copia mas adelante.

Uso:
    python scripts/backup_checkpoints_drive.py                 # paper_relela, paper_colab, paper_cenia, relela
    python scripts/backup_checkpoints_drive.py --roots paper_relela --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOTS = ("paper_relela", "paper_colab", "paper_cenia", "relela")
DRIVE_ROOT = "paper_checkpoints_backup"
FOLDER_MIME = "application/vnd.google-apps.folder"
SKIP_PARTS = {".recovery_staging"}
MANIFEST = REPO / "resultados_entrenamiento" / "checkpoint_backup_manifest.csv"


def gws_bin() -> str:
    return os.environ.get(
        "GWS_BIN",
        str(Path(os.environ.get("APPDATA", "")) / "npm/node_modules/@googleworkspace/cli/bin/gws.exe"),
    )


def gws(*args: str) -> dict:
    proc = subprocess.run([gws_bin(), *args], capture_output=True, text=True, encoding="utf-8")
    out = proc.stdout
    if proc.returncode != 0 or "{" not in out:
        raise RuntimeError(f"gws {' '.join(args[:3])} fallo (rc={proc.returncode}): {proc.stderr[-400:]}")
    return json.loads(out[out.index("{"):])


def q_escape(name: str) -> str:
    return name.replace("\\", "\\\\").replace("'", "\\'")


def find_child(parent: str, name: str, folder: bool) -> dict | None:
    mime = f" and mimeType='{FOLDER_MIME}'" if folder else f" and mimeType!='{FOLDER_MIME}'"
    params = {
        "q": f"name='{q_escape(name)}' and '{parent}' in parents and trashed=false{mime}",
        "fields": "files(id,name,md5Checksum,size)",
        "pageSize": 10,
    }
    files = gws("drive", "files", "list", "--params", json.dumps(params)).get("files", [])
    return files[0] if files else None


_folder_cache: dict[tuple[str, str], str] = {}


def ensure_folder(parent: str, name: str) -> str:
    key = (parent, name)
    if key not in _folder_cache:
        found = find_child(parent, name, folder=True)
        if found is None:
            body = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent]}
            found = gws("drive", "files", "create", "--json", json.dumps(body), "--params", json.dumps({"fields": "id"}))
        _folder_cache[key] = found["id"]
    return _folder_cache[key]


def hashes(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=list(DEFAULT_ROOTS), help="subcarpetas de logs/")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--expect-domain",
        default="gmail.com",
        help="dominio de la cuenta de Drive esperada (evita subir a la cuenta institucional por error)",
    )
    args = parser.parse_args()

    account = gws("drive", "about", "get", "--params", json.dumps({"fields": "user(emailAddress)"}))
    domain = account.get("user", {}).get("emailAddress", "").rsplit("@", 1)[-1]
    if domain != args.expect_domain:
        raise SystemExit(f"gws esta autenticado con una cuenta @{domain}, no @{args.expect_domain}: rehacer `gws auth login`.")

    ckpts = [
        p
        for name in args.roots
        if (REPO / "logs" / name).is_dir()
        for p in sorted((REPO / "logs" / name).rglob("*.ckpt"))
        if not SKIP_PARTS.intersection(p.parts)
    ]
    total_gb = sum(p.stat().st_size for p in ckpts) / 1e9
    print(f"{len(ckpts)} checkpoints, {total_gb:.2f} GB")

    rows: dict[str, dict[str, str]] = {}
    if MANIFEST.is_file():
        with MANIFEST.open(encoding="utf-8", newline="") as handle:
            rows = {r["path"]: r for r in csv.DictReader(handle)}

    root_id = None if args.dry_run else ensure_folder("root", DRIVE_ROOT)
    uploaded = skipped = 0
    for path in ckpts:
        rel = path.relative_to(REPO / "logs").as_posix()
        sha, md5 = hashes(path)
        if args.dry_run:
            print(f"[dry] {rel} {path.stat().st_size / 1e6:.0f} MB")
            continue
        parent = root_id
        for part in Path(rel).parent.parts:
            parent = ensure_folder(parent, part)
        existing = find_child(parent, path.name, folder=False)
        if existing and existing.get("md5Checksum") == md5:
            file_id = existing["id"]
            skipped += 1
        else:
            body = {"name": path.name, "parents": [parent]}
            if existing:  # contenido distinto: reemplazar el archivo existente
                created = gws(
                    "drive", "files", "update",
                    "--params", json.dumps({"fileId": existing["id"], "fields": "id,md5Checksum"}),
                    "--upload", str(path), "--upload-content-type", "application/octet-stream",
                )
            else:
                created = gws(
                    "drive", "files", "create",
                    "--json", json.dumps(body),
                    "--params", json.dumps({"fields": "id,md5Checksum"}),
                    "--upload", str(path), "--upload-content-type", "application/octet-stream",
                )
            if created.get("md5Checksum") != md5:
                raise RuntimeError(f"MD5 distinto tras subir {rel}: {created.get('md5Checksum')} != {md5}")
            file_id = created["id"]
            uploaded += 1
            print(f"[up] {rel}")
        rows[rel] = {"path": rel, "size": str(path.stat().st_size), "sha256": sha, "md5": md5, "drive_id": file_id}
        # Manifest after each file, so an interrupted run keeps its progress.
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "size", "sha256", "md5", "drive_id"])
            writer.writeheader()
            writer.writerows(rows[k] for k in sorted(rows))
    print(f"subidos={uploaded} ya_estaban={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
