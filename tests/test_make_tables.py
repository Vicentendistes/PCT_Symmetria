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


def test_only_the_robustness_table_departs_from_the_fixed_postprocess():
    # Hard-100k tables fix one post-process per head; transfer zero-shot L14-global uses its Hard valid-chosen DBSCAN_MS1.
    hard_departers = {t.name for t in mt.TABLES if t.name.startswith("hard") for m in t.models if m.post is not None}
    assert hard_departers == {"hard_postproceso"}
    transfer_departers = {
        (t.name, m.post) for t in mt.TABLES if not t.name.startswith("hard") for m in t.models if m.post is not None
    }
    assert transfer_departers <= {
        ("shapenet", mt.DBSCAN_MS1),
        ("scanobject", mt.DBSCAN_MS1),
        ("scanobject_fondo", mt.DBSCAN_MS1),
    }


def test_postprocess_chosen_on_valid_is_the_best_of_its_sweep():
    """The modes of the robustness table come from valid.h5, for every seed that has a sweep."""
    import json

    root = mt.CSV_PATH.parent
    sweeps = {
        "t2_6_pct_mha_l6_global_head/L6G_s13_valid_ppgrid_ms1/*": mt.DBSCAN_MS1,
        "t2_6_pct_mha_l14_global_head/L14G_s13_valid_ppgrid_ms1/*": mt.DBSCAN_MS1,
        "t2_6_pct_mha_l14_global_head/L14G_s17_valid_ppgrid_ms1/*": mt.DBSCAN_MS1,
        "t2_6_pct_mha_l14_global_head/L14G_s29_valid_ppgrid_ms1/*": mt.DBSCAN_MS1,
        "t2_6_pct_mha_l14_global_head/L14G_s42_valid_ppgrid_ms1/*": mt.DBSCAN_MS1,
        "t2_6_pct_mha_l14_query_head/L14Q_s13_valid_ppgrid_ms1/*": mt.DBSCAN_MS1,
        "t1_2_pointnet_dense/sweep_valid_hard100k/PND_s13_*": mt.SLOT_AGG_NMS,
        "t1_2_pointnet_dense/sweep_valid_hard100k/PND_s17_*": mt.SLOT_AGG_NMS,
        "t1_2_pointnet_dense/sweep_valid_hard100k/PND_s29_*": mt.SLOT_AGG_NMS,
        "t2_pointnet_dense_weighted_pool/sweep_valid_hard100k/*": mt.SLOT_AGG_NMS,
        "t2_pointnet_global_weighted_pool/sweep_valid_hard100k/*": mt.POSTPROCESS["global"],
        "t1_3_pointnet_global_fair/pp_sweep_PNG_s13/valid/*_c0.9_m1": mt.POSTPROCESS["global"],
    }
    for pattern, chosen in sweeps.items():
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in root.glob(pattern + "/summary.json")]
        assert len(runs) >= 2, pattern
        assert all(r["traceability"]["dataset_path"].endswith("valid.h5") for r in runs), pattern
        post = max(runs, key=lambda r: r["metrics"]["filtered"]["mAP_standard"])["postprocess_params"]
        got = (post["mode"], post["conf_threshold"])
        if post["mode"] != "none":
            got += (post["dbscan_eps"], post["dbscan_min_samples"], post["cluster_rep"])
        assert got == chosen, pattern


def test_main_table_declares_the_planned_seeds():
    assert {m.seeds for m in HARD.models if m.encoder == "PCT_MHA"} == {(13, 17, 29, 42)}


def test_alt_run_accepts_postprocess_grid_names_and_rejects_duplicates(tmp_path, rows):
    from dataclasses import replace

    alt_model = replace(mt.E14, alt_run="E14_pct_mha6_rsd01_seed_{s}__dbscan_mean")
    alt_table = mt.Table("t", "t", "t", mt.HARD, (alt_model,))
    renamed = [dict(r) for r in rows]
    _row(renamed, RUN.format(29))["run_name"] = "E14_pct_mha6_rsd01_seed_29__dbscan_mean"
    _, gaps = mt.build(_write(tmp_path, renamed), (alt_table,))
    assert gaps == []
    # Having both the primary name and the grid-suffixed name for the same seed must fail.
    renamed.append(dict(_row(rows, RUN.format(29))))
    with pytest.raises(mt.TableError):
        mt.build(_write(tmp_path, renamed), (alt_table,))


def test_no_square_table_matches_exact_recomputation_and_detects_drift(tmp_path):
    no_sq = next(t for t in mt.TABLES if t.name == "hard_sin_square")
    parts, gaps = mt.build(mt.CSV_PATH, (no_sq,))
    assert gaps == []
    assert "n = 6992 figuras (sin `cylinder`, `revolution` ni `square`; `All` las incluye)." in parts["tablas.md"]
    assert "n = 6992 shapes (cylinder, revolution and square excluded)" in parts["hard_sin_square.tex"]
    # Drift between evaluations.csv and summary.json must fail loudly.
    rows, _ = mt.read_rows(mt.CSV_PATH)
    e14_only = mt.Table("ns", "ns", "ns", mt.HARD, (mt.E14,), exclude_categories=("cylinder", "revolution", "square"))
    e14_rows = [dict(r) for r in rows if r["run_name"].startswith("E14_pct_mha6_rsd01_seed_")]
    _row(e14_rows, RUN.format(13))["filtered_mAP_standard"] = "0.999999"
    # Copy summaries next to synthetic CSV so lookup finds them and detects the mismatch.
    src_summaries = mt._index_summaries(mt.CSV_PATH.parent)
    for r in e14_rows:
        sp = src_summaries[(r["timestamp_utc"], r["run_name"])]
        dst = tmp_path / r["run_name"] / "summary.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(sp.read_bytes())
    with pytest.raises(mt.TableError, match="disagrees with evaluations.csv"):
        mt.build(_write(tmp_path, e14_rows), (e14_only,))


def test_external_baselines_frozen_on_valid_without_leakage():
    import json

    base = mt.CSV_PATH.parent / "baselines_external"
    frozen_files = sorted(base.rglob("*frozen.json"))
    assert len(frozen_files) >= 10
    for fp in frozen_files:
        payload = json.loads(fp.read_text(encoding="utf-8"))
        assert payload["calibration_split"] == "valid", fp
        assert payload["calibration_dataset"].endswith("valid.h5"), fp
        assert float(payload["epsilon_rate"]) == 0.01, fp
        assert float(payload["angle_threshold_deg"]) == 1.0, fp
        assert payload["operating_points"], fp
