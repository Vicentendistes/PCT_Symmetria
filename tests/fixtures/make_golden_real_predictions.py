"""Builds the golden fixture used by tests/test_golden_real_predictions.py.

Only needed to regenerate it on purpose. The 1-degree expectations are copied from the
``per_shape.csv`` written on the training node, not recomputed here. The 3-degree ones
have no node reference and are frozen from this code.

    python tests/fixtures/make_golden_real_predictions.py --eval-dir <eval/dataset> --test-h5 <test.h5>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.metrics.adapters import (  # noqa: E402
    evaluate_external_predictions,
    load_external_predictions,
    save_predictions_npz,
)
from src.metrics.core import aggregate_results  # noqa: E402

# Matched at 1 degree only thanks to the plane-distance tolerance: with half of it they fail.
DISTANCE_LIMITED = (
    "006230-astroid-undersampling+gaussian",
    "008901-lemniscate-undersampling",
    "017113-astroid-undersampling+gaussian",
)
METRICS = ("mAP_standard", "mAP_symmetria", "PHC", "micro_f1", "macro_f1_per_shape", "exact_match_rate", "fp_per_shape")


def pick(per_shape: pd.DataFrame) -> list[str]:
    """First shape (by id) of every category x K, then of every outcome not yet covered."""
    df = per_shape.sort_values("shape_id").copy()
    df["outcome"] = np.select(
        [df.exact_match == 1, df.n_pred == 0, df.tp == 0], ["exact", "empty", "all_wrong"], "partial"
    )
    chosen = df.drop_duplicates(["category", "k_gt"]).shape_id.tolist()
    for keys in (["k_gt", "outcome"], ["category", "outcome"], ["perturbation"]):
        for sid in df.drop_duplicates(keys).shape_id:
            if sid not in chosen:
                chosen.append(sid)
    return sorted({*chosen, *DISTANCE_LIMITED})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--test-h5", type=Path, required=True)
    args = ap.parse_args()

    node = pd.read_csv(args.eval_dir / "per_shape.csv")
    ids = pick(node)
    preds = load_external_predictions(args.eval_dir / "predictions.npz")
    with h5py.File(args.test_h5, "r") as src, h5py.File(HERE / "golden_shapes.h5", "w") as dst:
        for sid in ids:
            pts = src[sid]["points"][:]
            g = dst.create_group(sid)
            # The evaluator only uses the bounding box of the points: two corners are enough.
            g["points"] = np.stack([pts.min(axis=0), pts.max(axis=0)])
            if "planar_symmetries" in src[sid]:
                g["planar_symmetries"] = src[sid]["planar_symmetries"][:]
    save_predictions_npz(HERE / "golden_predictions.npz", ids, [preds[s] for s in ids])
    node[node.shape_id.isin(ids)].sort_values("shape_id").to_csv(
        HERE / "golden_per_shape_1deg.csv", index=False, lineterminator="\n"
    )

    frozen = {}
    for deg in (1.0, 3.0):
        run = evaluate_external_predictions(
            HERE / "golden_predictions.npz",
            HERE / "golden_shapes.h5",
            eval_kwargs={"angle_threshold_deg": deg, "epsilon_rate": 0.01, "eval_conf_threshold": 0.9},
            show_progress=False,
        )
        agg = aggregate_results(run.records)
        frozen[f"{deg:g}deg"] = {
            scope: {m: agg[scope][m] for m in METRICS} | {"count": agg[scope]["count"]}
            for scope in ("all", "filtered")
        }
    (HERE / "golden_expected.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
