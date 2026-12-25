"""The table generator refuses bad rows and never hides a missing seed."""

from __future__ import annotations

import csv
import random

import pytest

from scripts import make_tables as mt

HARD = next(t for t in mt.TABLES if t.name == "hard")
E14_TABLE = mt.Table("t", "t", "t", mt.HARD, (mt.E14,))
RUN = "E14_pct_mha6_rsd01_seed_{}"


@pytest.fixture
def rows():
    """Central rows of the complete model E14 (6 blocks, RSD 0.1), at 1 and 3 degrees."""
    return [r for r in mt.read_rows(mt.CSV_PATH)[0] if r["run_name"].startswith("E14_pct_mha6_rsd01_seed_")]


def _write(tmp_path, rows):
    path = tmp_path / "evaluations.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(rows, name):
    return next(r for r in rows if r["run_name"] == name)


def test_central_csv_has_no_contradictions():
    """Missing evaluations are fine while runs are pending. Bad rows are not."""
    parts, _ = mt.build(mt.CSV_PATH)
    assert {f"{t.name}.tex" for t in mt.TABLES} | {"tablas.md"} == set(parts)


def test_complete_model_has_every_seed_and_the_right_mean(tmp_path, rows):
    parts, gaps = mt.build(_write(tmp_path, rows), (E14_TABLE,))
    assert gaps == []
    values = [float(_row(rows, RUN.format(s))["filtered_mAP_standard"]) for s in (13, 17, 29, 42)]
    line = next(x for x in parts["tablas.md"].splitlines() if x.startswith("| `E14`"))
    for seed, value in zip((13, 17, 29, 42), values):
        assert f"s{seed} {value:.3f}" in line
    mean = sum(values) / 4
    sd = (sum((v - mean) ** 2 for v in values) / 3) ** 0.5
    assert f"{mean:.3f} ± {sd:.3f}" in line
    assert "4/4" in line and mt.PENDING not in line


def test_same_rows_in_any_order_give_the_same_tables(tmp_path, rows):
    parts, _ = mt.build(_write(tmp_path, rows), (E14_TABLE,))
    random.Random(0).shuffle(rows)
    shuffled, _ = mt.build(_write(tmp_path, rows), (E14_TABLE,))
    assert parts["t.tex"] == shuffled["t.tex"]


def test_output_does_not_depend_on_line_endings(tmp_path, rows):
    path = _write(tmp_path, rows)
    crlf = mt.build(path, (E14_TABLE,))
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    assert mt.build(path, (E14_TABLE,)) == crlf


@pytest.mark.parametrize("dropped", [RUN.format(29), RUN.format(29) + "_3deg"])
def test_missing_evaluation_stops_the_final_tables(tmp_path, rows, dropped, monkeypatch):
    monkeypatch.setattr(mt, "TABLES", (E14_TABLE,))
    monkeypatch.setattr(mt.build, "__defaults__", ((E14_TABLE,),))
    path = _write(tmp_path, [r for r in rows if r["run_name"] != dropped])
    out = tmp_path / "out"
    assert mt.main(["--csv", str(path), "--out", str(out)]) == 1
    assert not out.exists()
    assert mt.main(["--csv", str(path), "--out", str(out), "--allow-incomplete"]) == 0
    text = (out / "tablas.md").read_text(encoding="utf-8")
    assert "BORRADOR" in text and f"s29 {mt.PENDING}" in text
    assert (out / "t.tex").read_text(encoding="utf-8").startswith("% DRAFT")


@pytest.mark.parametrize(
    "column, value",
    [
        ("cluster_rep", "max_conf"),
        ("dbscan_min_samples", "1"),
        ("postprocess_mode", "slot_agg_nms"),
        ("eval_conf_threshold", "0.5"),
        ("epsilon_rate", "0.02"),
        ("complete", "False"),
        ("complete", ""),
        ("w_rsd", "0.3"),
        ("num_oa_layers", "14"),
        ("head_type", "global"),
        ("protocol", "tesis"),
        ("split", "valid"),
        ("seed", "17"),
        ("dedup_gt_planes", "True"),
        ("filtered_count", "100"),
        ("checkpoint_sha256", ""),
    ],
)
def test_row_that_contradicts_the_table_is_an_error(tmp_path, rows, column, value):
    _row(rows, RUN.format(13))[column] = value
    with pytest.raises(mt.TableError):
        mt.build(_write(tmp_path, rows), (E14_TABLE,))


def test_repeated_row_is_an_error(tmp_path, rows):
    rows.append(dict(_row(rows, RUN.format(13))))
    with pytest.raises(mt.TableError):
        mt.build(_write(tmp_path, rows), (E14_TABLE,))


def test_three_degree_row_from_another_postprocess_is_not_used(tmp_path, rows):
    _row(rows, RUN.format(13) + "_3deg")["source_cluster_rep"] = "max_conf"
    _, gaps = mt.build(_write(tmp_path, rows), (E14_TABLE,))
    assert gaps == [f"t: {RUN.format(13)} has no row at 3 degrees"]


def test_check_detects_an_outdated_file(tmp_path, capsys):
    args = ["--out", str(tmp_path / "out")]
    assert mt.main([*args, "--allow-incomplete"]) == 0
    assert mt.main([*args, "--check"]) == 0
    (tmp_path / "out" / "hard.tex").write_text("0.99", encoding="utf-8")
    assert mt.main([*args, "--check"]) == 1
    assert "hard.tex" in capsys.readouterr().out


def test_main_table_declares_the_planned_seeds():
    assert {m.seeds for m in HARD.models if m.encoder == "PCT_MHA"} == {(13, 17, 29, 42)}
