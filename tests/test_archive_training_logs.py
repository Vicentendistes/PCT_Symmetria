from pathlib import Path

from scripts.archive_training_logs import iter_files


def test_provisional_copies_are_not_archived(tmp_path: Path):
    for rel in ("E16/seed_13", "_preventivo_20261225/E20/seed_17", "E16/seed_13/eval"):
        (tmp_path / rel).mkdir(parents=True)
        (tmp_path / rel / "metrics.csv").write_text("epoch\n")
    assert [p.relative_to(tmp_path).as_posix() for p in iter_files(tmp_path)] == ["E16/seed_13/metrics.csv"]
