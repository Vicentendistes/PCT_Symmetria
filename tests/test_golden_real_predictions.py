"""Real predictions with frozen scores: any change to the metric shows up here.

60 shapes of the Symmetria Hard test split with the planes predicted by
``E20 (14 blocks, RSD 0.3)`` seed 17, a run with plenty of misses and false positives.
The 1-degree values per shape are the ones the training node wrote. See
``tests/fixtures/make_golden_real_predictions.py``.

Real outputs never have a false positive on K=0, two predictions for the same plane, or a
prediction close to two planes (checked on 3 full runs). Those cases are covered with
synthetic shapes in ``tests/test_metrics_evaluator.py``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.metrics.adapters import evaluate_external_predictions
from src.metrics.core import aggregate_results

FIXTURES = Path(__file__).parent / "fixtures"


def _score(deg: float):
    return evaluate_external_predictions(
        FIXTURES / "golden_predictions.npz",
        FIXTURES / "golden_shapes.h5",
        eval_kwargs={"angle_threshold_deg": deg, "epsilon_rate": 0.01, "eval_conf_threshold": 0.9},
        strict_ids=True,
        show_progress=False,
    ).records


def _node_rows() -> list[dict[str, str]]:
    with (FIXTURES / "golden_per_shape_1deg.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_golden_fixture_covers_every_kind_of_shape():
    rows = _node_rows()
    assert len(rows) == 60
    assert len({r["category"] for r in rows}) == 10
    assert {int(r["k_gt"]) for r in rows} == set(range(12))
    assert any(r["n_pred"] == "0" and r["k_gt"] != "0" for r in rows), "shape with no prediction"
    assert {"0", "1"} == {r["exact_match"] for r in rows}


def test_golden_real_predictions_per_shape():
    records = {r.shape_id: r.to_flat_dict() for r in _score(1.0)}
    rows = _node_rows()
    assert set(records) == {r["shape_id"] for r in rows}
    for row in rows:
        got = records[row["shape_id"]]
        for name, text in row.items():
            if name in ("shape_id", "category", "perturbation") or text == "":
                assert got[name] == text, (row["shape_id"], name)
            else:
                assert got[name] == pytest.approx(float(text), abs=1e-9), (row["shape_id"], name)


@pytest.mark.parametrize("deg", [1.0, 3.0])
def test_golden_real_predictions_aggregate(deg):
    expected = json.loads((FIXTURES / "golden_expected.json").read_text(encoding="utf-8"))
    summary = aggregate_results(_score(deg))
    for scope, values in expected[f"{deg:g}deg"].items():
        for name, value in values.items():
            assert summary[scope][name] == pytest.approx(value, abs=1e-12), (scope, name)
