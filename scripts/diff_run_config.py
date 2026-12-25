"""Compare the configuration of a run against its reference: only declared changes may differ.

Use it before spending GPU and before comparing two results. It prints every difference and
fails if one was not declared with ``--allow``, or if something was declared but did not change
(sign that the wrong YAML was launched).

    python scripts/diff_run_config.py runs/E20/seed_13 runs/E16/seed_13 --allow model.w_rsd
    python scripts/diff_run_config.py configs/paper/core/new.yaml runs/E16/seed_13 --allow "model.*"

Each side is a run folder (config_resolved.yaml + run_meta.json) or a YAML file. A YAML file has
no metadata, and overrides passed to the runner by command line (--batch-size...) do not appear
in it. Seed and dataset path are ignored: seeds of one experiment must compare as equal, and the
dataset itself is compared by name and SHA-256.

Exit code: 0 = only declared differences, 1 = undeclared or missing change, 2 = cannot read.
"""

from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import sys
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_experiment import _coerce_yaml_sci_float, resolve_training_config  # noqa: E402

IGNORED = {"seed_everything", "data.dataset_path"}
IGNORED_PREFIXES = ("trainer.logger.",)  # the runner always trains with logger=False
# run_meta.json fields that change the result and are not in config_resolved.yaml.
META_FIELDS = ("dataset_name", "init_checkpoint_sha256")
# Reported, never an error: the user decides whether they matter.
META_NOTES = ("git_commit", "git_dirty", "gpu_name")
MISSING = "<no está>"


def flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict) and node:
        items = [(f"{prefix}.{k}" if prefix else str(k), v) for k, v in node.items()]
    elif isinstance(node, list) and node:
        items = [(f"{prefix}[{i}]", v) for i, v in enumerate(node)]
    else:
        return {prefix: _coerce_yaml_sci_float(node)}
    return {key: value for path, child in items for key, value in flatten(child, path).items()}


def matches(key: str, pattern: str) -> bool:
    return key == pattern or fnmatchcase(key, pattern)  # '==' first: keys like callbacks[0] contain wildcards


def load_side(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return ({flat key: value}, run_meta or None)."""
    if path.is_dir():
        cfg = yaml.safe_load((path / "config_resolved.yaml").read_text(encoding="utf-8")) or {}
        meta_file = path / "run_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else None
    else:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg, meta = resolve_training_config(raw, seed=0, dataset_path=Path(".")), None
    flat = {k: v for k, v in flatten(cfg).items() if k not in IGNORED and not k.startswith(IGNORED_PREFIXES)}
    return flat, meta


def add_meta(flat: dict[str, Any], meta: dict[str, Any]) -> None:
    for field in META_FIELDS:
        flat[f"meta.{field}"] = meta.get(field)


def dataset_hashes(meta: dict[str, Any]) -> dict[str, str]:
    files = meta.get("dataset_fingerprint") or {}
    return {f"meta.dataset_sha256[{name}]": info.get("sha256") for name, info in files.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", type=Path, help="run folder or YAML to check")
    parser.add_argument("reference", type=Path, help="run folder or YAML it is compared with")
    parser.add_argument("--allow", nargs="+", default=[], metavar="KEY", help="declared changes; accepts wildcards (model.*)")
    args = parser.parse_args(argv)

    try:
        new, new_meta = load_side(args.new)
        ref, ref_meta = load_side(args.reference)
    except (OSError, ValueError, yaml.YAMLError) as err:
        print(f"[ERROR] no se pudo leer la configuración: {err}", file=sys.stderr)
        return 2

    if new_meta is not None and ref_meta is not None:
        add_meta(new, new_meta)
        add_meta(ref, ref_meta)
        new_hashes, ref_hashes = dataset_hashes(new_meta), dataset_hashes(ref_meta)
        if new_hashes and ref_hashes:  # older runs did not record them
            new.update(new_hashes)
            ref.update(ref_hashes)
        for field in META_NOTES:
            if new_meta.get(field) != ref_meta.get(field):
                print(f"[nota]  {field}: {ref_meta.get(field)} -> {new_meta.get(field)}")
    else:
        print("[nota]  sin run_meta.json en ambos lados: no se compara dataset ni checkpoint inicial")

    changed = {k: (ref.get(k, MISSING), new.get(k, MISSING)) for k in sorted(new.keys() | ref.keys())}
    changed = {k: v for k, v in changed.items() if v[0] != v[1]}
    undeclared = [k for k in changed if not any(matches(k, pat) for pat in args.allow)]
    unused = [pat for pat in args.allow if not any(matches(k, pat) for k in changed)]

    for key, (before, after) in changed.items():
        print(f"[{'NO DECLARADO' if key in undeclared else 'ok'}]  {key}: {before!r} -> {after!r}")
    for pat in unused:
        print(f"[NO CAMBIÓ]  {pat}: declarado en --allow, pero es igual en ambos lados")
    if undeclared or unused:
        print(f"FALLA: {len(undeclared)} cambio(s) sin declarar, {len(unused)} declarado(s) sin efecto.")
        return 1
    print(f"OK: {len(changed)} cambio(s), todos declarados.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
