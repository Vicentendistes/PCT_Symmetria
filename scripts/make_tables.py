"""Paper tables from ``resultados_evaluacion/paper/evaluations.csv`` and nothing else.

    python scripts/make_tables.py                     # final tables: fails if anything is missing
    python scripts/make_tables.py --allow-incomplete  # draft, with every gap marked as "pend."
    python scripts/make_tables.py --check             # are the files on disk up to date?

The same CSV always gives the same bytes. Rows are accepted only if the run is complete,
its architecture is the declared one and its post-processing is the one fixed for its
head: DBSCAN + mean for dense heads, none for global heads. The only exception is the
robustness table, which adds the mode chosen on the validation split. Seeds are never dropped:
each one is printed next to the mean and the sample standard deviation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "resultados_evaluacion" / "paper" / "evaluations.csv"
OUT_DIR = ROOT / "resultados_evaluacion" / "paper" / "tablas"

POSTPROCESS = {"dense": ("dbscan", 0.9, 0.015, 10, "mean"), "global": ("none", 0.9), "query_attn": ("none", 0.9)}
# Chosen on valid.h5, never on test (sweeps in resultados_evaluacion/paper/*/*valid*).
DBSCAN_MS1 = ("dbscan", 0.9, 0.015, 1, "mean")
SLOT_AGG_NMS = ("slot_agg_nms", 0.9, 0.015, 10, "mean")
SEEDS4 = (13, 17, 29, 42)
SEEDS3 = (13, 17, 29)
PENDING = "pend."

METRICS = {
    "map": "filtered_mAP_standard",
    "f1": "filtered_micro_f1",
    "prec": "filtered_micro_precision",
    "exact": "filtered_exact_match_rate",
    "fp": "filtered_fp_per_shape",
    "all": "all_mAP_standard",
}


class TableError(RuntimeError):
    """The CSV contradicts what the tables declare. Never downgraded to a warning."""


@dataclass(frozen=True)
class Model:
    label: str
    label_en: str
    run: str  # run_name of the 1-degree row, with {s} (seed) and {f} (fold)
    seeds: tuple[int, ...]
    encoder: str
    head: str
    w_rsd: float
    blocks: int | None = None  # None: the encoder has no attention blocks
    protocol: str = "paper"
    post: tuple | None = None  # None: the fixed one of its head
    first_seed_run: str | None = None  # seed 13 of the fine-tuning has no seed in its name
    alt_run: str | None = None  # --postprocess-grid variant name (e.g. __none, __dbscan_mean)
    external_mode: str | None = None  # source_postprocess_mode for non-neural/hybrid external runs

    @property
    def postprocess(self) -> tuple:
        if self.head == "external":
            return ("external", self.external_mode)
        return self.post or POSTPROCESS[self.head]

    def run_name(self, seed: int, fold: int) -> str:
        pattern = self.first_seed_run if seed == 13 and self.first_seed_run else self.run
        return pattern.format(s=seed, f=fold)

    def run_names(self, seed: int, fold: int) -> tuple[str, ...]:
        primary = self.run_name(seed, fold)
        if self.alt_run:
            return (primary, self.alt_run.format(s=seed, f=fold))
        return (primary,)


@dataclass(frozen=True)
class Table:
    name: str
    title: str
    title_en: str
    dataset: str  # with {f} if there are folds
    models: tuple[Model, ...]
    degrees: tuple[int, ...] = (1, 3)
    detail: int = 1  # tolerance of F1, precision, exact and FP
    folds: tuple[int, ...] = (0,)
    split: str = "test"  # "full": external dataset never used for training
    exclude_categories: tuple[str, ...] = ("cylinder", "revolution")
    note: str = ""


@dataclass
class Cell:
    """One model: metric -> seed -> value (averaged over folds), plus the shape count."""

    values: dict[tuple[int, str], dict[int, float | None]] = field(default_factory=dict)
    count: int = 0


def _pct(code: str, text: str, text_en: str, run: str, blocks: int, w_rsd: float, seeds=SEEDS4, head="dense"):
    return Model(f"`{code}` ({text})", text_en, run, seeds, "PCT_MHA", head, w_rsd, blocks)


E14 = _pct("E14", "6 blq, RSD 0.1", "6 blocks, RSD 0.1", "E14_pct_mha6_rsd01_seed_{s}", 6, 0.1)
E16 = _pct("E16", "14 blq, RSD 0.1", "14 blocks, RSD 0.1", "E16_pct_mha14_rsd01_seed_{s}", 14, 0.1)
E19 = _pct("E19", "14 blq, sin RSD", "14 blocks, no RSD", "E19_pct_mha14_no_rsd_seed_{s}", 14, 0.0)
E20 = _pct("E20", "14 blq, RSD 0.3", "14 blocks, RSD 0.3", "E20_pct_mha14_rsd03_seed_{s}", 14, 0.3)
L6G = replace(
    _pct("L6-global", "6 blq, cabeza global, RSD 0.1", "6 blocks, global head, RSD 0.1", "L6G_s{s}_hard100k", 6, 0.1, SEEDS4, "global"),
    alt_run="L6G_s{s}_hard100k__none",
)
L6_NOFFN = _pct("L6-noFFN", "6 blq sin FFN, RSD 0.1", "6 blocks, no FFN, RSD 0.1", "T2_pct_mha_l6_no_ffn_hard100k_seed_{s}", 6, 0.1, SEEDS4, "dense")
L6_NOOFFSET = _pct(
    "T2-5", "L6-global sin offset", "L6-global without offset",
    "T25_L6G_noOffset_s{s}_hard100k__none", 6, 0.1, (13, 17), "global",
)
POINTNEXT_B = Model(
    "`PointNeXt-B` (cabeza global, RSD 0.1)", "PointNeXt-B, global head, RSD 0.1",
    "PNXT_B_global_s{s}_hard100k__none", (13, 29), "PointNeXt", "global", 0.1,
)
L14G = _pct("L14-global", "14 blq, cabeza global, RSD 0.3", "14 blocks, global head, RSD 0.3", "T2_pct_mha_l14_global_head_hard100k_seed_{s}", 14, 0.3, SEEDS4, "global")
L14Q = _pct("L14-query", "14 blq, cabeza query, RSD 0.3", "14 blocks, query head, RSD 0.3", "T2_pct_mha_l14_query_head_hard100k_seed_{s}", 14, 0.3, (13,), "query_attn")
WARM = _pct("E16 + warmup5", "14 blq, RSD 0.1, 5 ép de warmup", "14 blocks, RSD 0.1, warmup", "I10_e16_warmup5_200_seed_{s}", 14, 0.1, (13, 17))
WARM_E20 = _pct("E20 + warmup5", "14 blq, RSD 0.3, 5 ép de warmup", "14 blocks, RSD 0.3, warmup", "I10_e20_warmup5_200_seed_{s}", 14, 0.3, (17, 42))
E21_NOROT = _pct("E21 sin SO(3)", "14 blq, RSD 0.3, sin rotación SO(3)", "14 blocks, RSD 0.3, no SO(3) rot.", "T2_pct_mha_l14_rsd03_no_rot_hard100k_seed_{s}", 14, 0.3, (13, 29), "dense")
PND = Model("`PND` (PointNet, cabeza densa, RSD 0.3)", "PointNet, dense head, RSD 0.3", "PND_s{s}_hard100k", SEEDS3, "PointNetDense", "dense", 0.3)
PNG = Model("`PNG` (PointNet, cabeza global, RSD 0.3)", "PointNet, global head, RSD 0.3", "PNG_s{s}_hard100k", SEEDS3, "PointNet", "global", 0.3)
PND10M = Model("`PND` 10,5 M (ancho ×4.9, RSD 0.3)", "PointNet, dense head, 10.5M params, RSD 0.3", "T2_pointnet_dense_param_matched_hard100k_seed_{s}", (13,), "PointNetDense", "dense", 0.3)
PNDW = Model("`PND` + pooling ponderado", "PointNet, dense head, weighted pooling", "PNDW_s{s}_hard100k", (13,), "PointNetDense", "dense", 0.3)
PNGW = Model("`PNG` + pooling ponderado", "PointNet, global head, weighted pooling", "PNGW_s{s}_hard100k", (13,), "PointNet", "global", 0.3)


def _ext(
    label: str,
    label_en: str,
    run: str,
    external_mode: str,
    seeds: tuple[int, ...] = (0,),
    protocol: str = "external_baseline",
) -> Model:
    return Model(label, label_en, run, seeds, "external", "external", 0.0, None, protocol, None, None, None, external_mode)


def _external_baselines(split_tag: str) -> tuple[Model, ...]:
    return (
        _ext("`FAST` nativo (default)", "FAST native (default)", f"BASE_fast_native_{split_tag}_1deg", "fast_native"),
        _ext("`FAST` nativo (`valid-cal`, best F1)", "FAST native (valid-cal, best F1)", f"BASE_fast_native_validcal_best_f1_{split_tag}_1deg", "fast_valid_cal_best_f1"),
        _ext("`FAST` nativo (`valid-cal`, best mAP)", "FAST native (valid-cal, best mAP)", f"BASE_fast_native_validcal_best_map_{split_tag}_1deg", "fast_valid_cal_best_map"),
        _ext("`FAST` adaptado esparsas (default)", "FAST adapted-sparse (default)", f"BASE_fast_adapted_sparse_{split_tag}_1deg", "fast_adapted_sparse"),
        _ext("`FAST` adaptado esparsas (`valid-cal`, best F1)", "FAST adapted-sparse (valid-cal, best F1)", f"BASE_fast_adapted_sparse_validcal_best_f1_{split_tag}_1deg", "fast_valid_cal_best_f1"),
        _ext("`FAST` adaptado esparsas (`valid-cal`, best mAP)", "FAST adapted-sparse (valid-cal, best mAP)", f"BASE_fast_adapted_sparse_validcal_best_map_{split_tag}_1deg", "fast_valid_cal_best_map"),
        _ext("Baseline geométrico (`valid-cal`, best F1)", "Geometric baseline (valid-cal, best F1)", f"BASE_geometric_best_f1_{split_tag}_1deg", "geometric_best_f1"),
        _ext("Baseline geométrico (`valid-cal`, best mAP)", "Geometric baseline (valid-cal, best mAP)", f"BASE_geometric_best_map_{split_tag}_1deg", "geometric_best_map"),
    )


def _transfer(
    suffix: str,
    zero_shot_run: str,
    l14g_zs_run: str | None = None,
    l14g_ft_tag: str | None = None,
) -> tuple[Model, ...]:
    pct = dict(encoder="PCT_MHA", head="dense", w_rsd=0.3, blocks=14)
    out = [
        Model("`E20` tesis, sin ajuste", "Zero-shot (E20 thesis)", zero_shot_run, (13,), protocol="tesis", **pct),
    ]
    if l14g_zs_run is not None:
        out.append(
            Model(
                "`L14-global`, sin ajuste (`DBSCAN+mean ms=1`)",
                "Zero-shot (L14-global, DBSCAN+mean ms=1)",
                l14g_zs_run,
                SEEDS4,
                encoder="PCT_MHA",
                head="global",
                w_rsd=0.3,
                blocks=14,
                protocol="paper",
                post=DBSCAN_MS1,
            )
        )
    out += [
        Model(
            "`E20` tesis + ajuste en ShapeNet",
            "Fine-tuned on ShapeNet (E20 thesis)",
            "E20_shapenet_ft_fold{f}_s{s}_" + suffix,
            SEEDS3,
            protocol="paper_finetune",
            first_seed_run="E20_shapenet_ft_fold{f}_" + suffix,
            **pct,
        ),
    ]
    if l14g_ft_tag is not None:
        out += [
            Model(
                "`L14-global` + ajuste en ShapeNet (`DBSCAN+mean ms=1`)",
                "Fine-tuned on ShapeNet (L14-global, DBSCAN+mean ms=1)",
                f"T1_4_L14G_FT_f{{f}}_s{{s}}_{l14g_ft_tag}__dbscan_mean",
                SEEDS3,
                encoder="PCT_MHA",
                head="global",
                w_rsd=0.3,
                blocks=14,
                protocol="paper",
                post=DBSCAN_MS1,
            ),
            Model(
                "`L14-global` + ajuste en ShapeNet (`none`)",
                "Fine-tuned on ShapeNet (L14-global, none)",
                f"T1_4_L14G_FT_f{{f}}_s{{s}}_{l14g_ft_tag}__none",
                SEEDS3,
                encoder="PCT_MHA",
                head="global",
                w_rsd=0.3,
                blocks=14,
                protocol="paper",
            ),
        ]
    out.append(
        Model(
            "Desde cero en ShapeNet",
            "From scratch on ShapeNet",
            "E20_shapenet_scratch_fold{f}_s{s}_" + suffix,
            SEEDS3,
            first_seed_run="E20_shapenet_scratch_fold{f}_" + suffix,
            **pct,
        )
    )
    return tuple(out)


def _both_modes(
    model: Model, suffix: str, post: tuple, text: str, *, alt_suffix: str | None = None
) -> tuple[Model, Model]:
    """The model with the fixed post-processing and with the one chosen on valid."""
    fixed = {"dense": "DBSCAN + mean", "global": "none"}[model.head]
    return (
        replace(model, label=f"{model.label}, {fixed} (fijo)", label_en=f"{model.label_en}, {fixed} (fixed)"),
        replace(
            model,
            label=f"{model.label}, {text} (valid)",
            label_en=f"{model.label_en}, {text} (chosen on validation)".replace("_", "\\_"),
            run=model.run + suffix,
            alt_run=(model.run + alt_suffix) if alt_suffix else None,
            post=post,
        ),
    )


HARD = "Symmetria-Hard-100k-preproc"
FOLDS = (0, 1, 2)
FOLD_NOTE = (
    "Cada semilla es la media de los 3 folds. El modelo `E20` sin ajuste es un solo checkpoint. "
    "En `L14-global` FT (inicialización pareada s13/17/29), `fold_k/valid.h5` da `none` 0.401 vs `DBSCAN+mean ms=1` 0.386 a 1° "
    "(5/9 vs 4/9) pero `DBSCAN+mean ms=1` gana 9/9 a 3° (0.726 vs 0.680), en F1 (0.263 vs 0.117) y en FP/fig (2.52 vs 12.62); se reportan ambos."
)
TABLES = (
    Table("hard", "Symmetria Hard-100k, test", "Symmetria Hard-100k test", HARD, (PNG, PND, E14, E19, E16, E20)),
    Table(
        "hard_ablaciones",
        "Ablaciones en Symmetria Hard-100k, test",
        "Ablations, Symmetria Hard-100k test",
        HARD,
        (L6G, L6_NOFFN, L6_NOOFFSET, L14G, L14Q, WARM, WARM_E20, E21_NOROT, PND10M, PNDW, PNGW, POINTNEXT_B),
        note=(
            "Con 1 o 2 semillas no se puede afirmar una diferencia entre modelos. "
            "`T2-5` muestra s13/s17 y `PointNeXt-B` s13/s29, de tres semillas planificadas en cada caso."
        ),
    ),
    Table(
        "hard_postproceso",
        "Robustez al post-proceso, Symmetria Hard-100k, test",
        "Robustness to post-processing, Symmetria Hard-100k test",
        HARD,
        (
            *_both_modes(L6G, "_dbscan_ms1", DBSCAN_MS1, "DBSCAN + mean, min_samples 1", alt_suffix="__dbscan_mean"),
            replace(L6_NOOFFSET, label=f"{L6_NOOFFSET.label}, none (fijo)", label_en=f"{L6_NOOFFSET.label_en}, none (fixed)"),
            replace(
                L6_NOOFFSET,
                label=f"{L6_NOOFFSET.label}, DBSCAN + mean, min_samples 1 (valid)",
                label_en=f"{L6_NOOFFSET.label_en}, DBSCAN + mean, min_samples 1 (chosen on validation)",
                run="T25_L6G_noOffset_s{s}_hard100k__dbscan_mean",
                post=DBSCAN_MS1,
            ),
            replace(
                POINTNEXT_B,
                label=f"{POINTNEXT_B.label}, none (valid)",
                label_en=f"{POINTNEXT_B.label_en}, none (chosen on validation)",
            ),
            replace(
                POINTNEXT_B,
                label=f"{POINTNEXT_B.label}, DBSCAN + mean, min_samples 1",
                label_en=f"{POINTNEXT_B.label_en}, DBSCAN + mean, min. samples 1",
                run="PNXT_B_global_s{s}_hard100k__dbscan_mean",
                post=DBSCAN_MS1,
            ),
            replace(L14G, label=f"{L14G.label}, none (fijo)", label_en=f"{L14G.label_en}, none (fixed)"),
            replace(
                L14G,
                label=f"{L14G.label}, DBSCAN + mean, min_samples 1 (valid)",
                label_en=f"{L14G.label_en}, DBSCAN + mean, min_samples 1 (chosen on validation)",
                run="L14G_s{s}_hard100k__dbscan_mean",
                alt_run="T2_pct_mha_l14_global_head_hard100k_seed_{s}_hard__dbscan_mean",
                post=DBSCAN_MS1,
            ),
            replace(L14Q, label=f"{L14Q.label}, none (fijo)", label_en=f"{L14Q.label_en}, none (fixed)"),
            replace(
                L14Q,
                label=f"{L14Q.label}, DBSCAN + mean, min_samples 1 (valid)",
                label_en=f"{L14Q.label_en}, DBSCAN + mean, min_samples 1 (chosen on validation)",
                run="T2_pct_mha_l14_query_head_hard100k_seed_{s}_hard__dbscan_mean",
                post=DBSCAN_MS1,
            ),
            *_both_modes(PND, "_slotnms", SLOT_AGG_NMS, "slot_agg_nms"),
            *_both_modes(PNDW, "_slotnms", SLOT_AGG_NMS, "slot_agg_nms"),
        ),
        note="El modo se eligió por mAP en valid. En `L6-global` se eligió con s13 y se aplicó igual a las demás "
        "(en valid de s29 y s42 gana `none` a 1°, igual que en test, aunque `DBSCAN+mean` gana 4/4 a 3°). "
        "En `L14-global` (4/4 semillas), valid elige `DBSCAN+mean` unánimemente "
        "(s13 `0.748` > `0.731` > `0.716`; s17 `0.778` > `0.761` > `0.725`; s29 `0.704` > `0.685` > `0.659`; s42 `0.650` > `0.629` > `0.608`). "
        "En `L14-query` s13, valid también elige `DBSCAN+mean` (`0.592` > `0.515` > `0.509`). "
        "En `T2-5`, valid elige `DBSCAN+mean ms=1` en s13/s17. "
        "En `PointNeXt-B`, valid elige `none` en s13/s29. Son 2 de 3 semillas por modelo. "
        "`PNG` y su variante ponderada eligen `none`, el mismo de la tabla principal. "
        "`E14`, `E16`, `E19` y `E20` no tienen barrido en valid.",
    ),
    Table(
        "hard_sin_square",
        "Robustez sin categoría square (I-11), Symmetria Hard-100k, test",
        "Robustness without square category, Symmetria Hard-100k test",
        HARD,
        (PNG, PND, E14, E19, E16, E20, L6G, L14G),
        exclude_categories=("cylinder", "revolution", "square"),
        note="Excluye `square` por defecto de anotación en Symmetria (`I-11`); recalculado de forma exacta desde "
        "`metrics.by_category` del `summary.json` verificado de cada corrida.",
    ),
    Table(
        "intermediate2",
        "Symmetria Intermediate-2-100k, test",
        "Symmetria Intermediate-2-100k test",
        "Symmetria-Intermediate-2-100k-preproc",
        (E20,),
    ),
    Table(
        "shapenet",
        "ShapeNet-850, test de 3 folds",
        "ShapeNet-850, 3-fold test",
        "ShapeNet_Symmetry_850-folds/fold_{f}",
        _transfer("shapenet_fold{f}_test_1deg", "E20_zeroshot_fold{f}_shapenet_fold{f}_test_1deg", "L14G_s{s}_zeroshot_shapenet_fold{f}_dbscan_ms1", "shapenet"),
        folds=FOLDS,
        note=FOLD_NOTE,
    ),
    Table(
        "scanobject",
        "ScanObject sin fondo",
        "ScanObject, object only",
        "ScanObject_Symmetry_Final-preproc_scanobject",
        _transfer("scanobject_objonly_1deg", "E20_scanobject_objonly_mean_1deg", "L14G_s{s}_zeroshot_scanobject_objonly_dbscan_ms1", "scanobj"),
        degrees=(1, 3, 5),
        detail=3,
        folds=FOLDS,
        split="full",
        note=FOLD_NOTE,
    ),
    Table(
        "scanobject_fondo",
        "ScanObject con fondo",
        "ScanObject, with background",
        "ScanObject_Symmetry_Final-preproc_scanobject_bg",
        _transfer("scanobject_withbg_1deg", "E20_scanobject_withbg_mean_1deg", "L14G_s{s}_zeroshot_scanobject_withbg_dbscan_ms1", "scanobj_bg"),
        degrees=(1, 3, 5),
        detail=3,
        folds=FOLDS,
        split="full",
        note=FOLD_NOTE,
    ),
    Table(
        "hard_baselines_hibrido",
        "Baselines externos e híbrido (calibrados en valid.h5), Symmetria Hard-100k, test",
        "External baselines and hybrid (valid.h5-calibrated), Symmetria Hard-100k test",
        HARD,
        (
            *_external_baselines("hard_test"),
            _ext("`E20` (14 blq, RSD 0.3) + ICP reflexivo", "E20 (14 blocks, RSD 0.3) + reflective ICP", "BASE_icp_E20_s{s}_hard_test_1deg", "reflective_icp", SEEDS4, "external_hybrid"),
            _ext("`E20` (14 blq, RSD 0.3) + Híbrido (`valid-cal`, best F1)", "E20 (14 blocks, RSD 0.3) + Hybrid (valid-cal, best F1)", "BASE_hybrid_E20_s{s}_best_f1_hard_test_1deg", "hybrid_best_f1", SEEDS4, "external_hybrid"),
            _ext("`E20` (14 blq, RSD 0.3) + Híbrido (`valid-cal`, best mAP)", "E20 (14 blocks, RSD 0.3) + Hybrid (valid-cal, best mAP)", "BASE_hybrid_E20_s{s}_best_map_hard_test_1deg", "hybrid_best_map", SEEDS4, "external_hybrid"),
            _ext("`L14-global` (14 blq, global, RSD 0.3) + ICP reflexivo", "L14-global (14 blocks, global, RSD 0.3) + reflective ICP", "BASE_icp_L14G_s{s}_hard_test_1deg", "reflective_icp", SEEDS4, "external_hybrid"),
            _ext("`L14-global` (14 blq, global, RSD 0.3) + Híbrido (`valid-cal`, best F1)", "L14-global (14 blocks, global, RSD 0.3) + Hybrid (valid-cal, best F1)", "BASE_hybrid_L14G_s{s}_best_f1_hard_test_1deg", "hybrid_best_f1", SEEDS4, "external_hybrid"),
            _ext("`L14-global` (14 blq, global, RSD 0.3) + Híbrido (`valid-cal`, best mAP)", "L14-global (14 blocks, global, RSD 0.3) + Hybrid (valid-cal, best mAP)", "BASE_hybrid_L14G_s{s}_best_map_hard_test_1deg", "hybrid_best_map", SEEDS4, "external_hybrid"),
            _ext("`L14-query` (14 blq, query, RSD 0.3) + ICP reflexivo", "L14-query (14 blocks, query, RSD 0.3) + reflective ICP", "L14Q_s{s}_icp_1deg", "reflective_icp", (13,), "external_hybrid"),
            _ext("`L14-query` (14 blq, query, RSD 0.3) + Híbrido (`L14G valid`, best F1)", "L14-query (14 blocks, query, RSD 0.3) + Hybrid (L14G valid, best F1)", "L14Q_s{s}_hybrid_l14g_frozen_best_f1_1deg", "hybrid_best_f1", (13,), "external_hybrid"),
            _ext("`L14-query` (14 blq, query, RSD 0.3) + Híbrido (`L14G valid`, best mAP)", "L14-query (14 blocks, query, RSD 0.3) + Hybrid (L14G valid, best mAP)", "L14Q_s{s}_hybrid_l14g_frozen_best_map_1deg", "hybrid_best_map", (13,), "external_hybrid"),
        ),
        note="Todos los umbrales de `valid-cal` e híbrido fueron congelados estrictamente en `Symmetria-Hard-100k/valid.h5` (n = 19.998, cero fuga de test; ver `baselines_external/*/*_valid_frozen.json`). En `L14-query` s13 (1/1 semilla), el híbrido aplica los parámetros congelados de `L14-global` (`δ=0.05, τ=0.6` y `δ=0.15, τ=1.2`); calibrado en el `valid.h5` propio de `L14-query` (`δ=0.1, τ=0.55`) obtiene `best F1` 0.905@1° / 0.945@3° (F1 0.931, Ex 78.9 %, FP 0.12). `FAST` fijado en `yishailavi11/propose_and_verify@0b1dbaa7`.",
    ),
    Table(
        "shapenet_baselines",
        "Baselines externos en ShapeNet-850 completo",
        "External baselines, ShapeNet-850 full",
        "ShapeNet_Symmetry_850-preproc_shapenet",
        _external_baselines("shapenet_full"),
        split="full",
        note="Umbrales `valid-cal` congelados en `Symmetria-Hard-100k/valid.h5` y transferidos sin reajuste.",
    ),
    Table(
        "scanobject_baselines",
        "Baselines externos en ScanObject sin fondo",
        "External baselines, ScanObject object only",
        "ScanObject_Symmetry_Final-preproc_scanobject",
        _external_baselines("scanobject_objonly"),
        degrees=(1, 3, 5),
        detail=3,
        split="full",
        note="Umbrales `valid-cal` congelados en `Symmetria-Hard-100k/valid.h5` y transferidos sin reajuste.",
    ),
    Table(
        "scanobject_fondo_baselines",
        "Baselines externos en ScanObject con fondo",
        "External baselines, ScanObject with background",
        "ScanObject_Symmetry_Final-preproc_scanobject_bg",
        _external_baselines("scanobject_withbg"),
        degrees=(1, 3, 5),
        detail=3,
        split="full",
        note="Umbrales `valid-cal` congelados en `Symmetria-Hard-100k/valid.h5` y transferidos sin reajuste.",
    ),
)


def _num(text: str) -> float | None:
    return float(text) if text not in ("", None) else None


def postprocess_of(row: dict[str, str]) -> tuple:
    """Post-processing that produced the planes, also for re-scorings of saved planes."""
    pre = "source_" if row["postprocess_mode"] == "external" else ""
    mode, conf = row[pre + "postprocess_mode"], _num(row[pre + "post_conf_threshold"])
    if mode == "none":  # ignores the clustering parameters
        return (mode, conf)
    samples = _num(row[pre + "dbscan_min_samples"])
    return (mode, conf, _num(row[pre + "dbscan_eps"]), None if samples is None else int(samples), row[pre + "cluster_rep"])


def _is_true(text: str) -> bool:
    return str(text).strip().casefold() in ("true", "1", "1.0")


def _check_common(row: dict[str, str], model: Model, split: str) -> None:
    name = row["run_name"]
    if model.head == "external":
        got_ext = (row["postprocess_mode"], row["source_postprocess_mode"])
        if got_ext != model.postprocess:
            raise TableError(f"{name}: external post-processing {got_ext}, expected {model.postprocess}")
    elif postprocess_of(row) != model.postprocess:
        raise TableError(f"{name}: post-processing {postprocess_of(row)}, expected {model.postprocess}")
    if _num(row["epsilon_rate"]) != 0.01:
        raise TableError(f"{name}: epsilon_rate = {row['epsilon_rate']!r}, expected 0.01")
    # Saved planes were already cut at 0.9 by their post-processing (checked above), so a
    # re-scoring may leave this one empty.
    allowed = (0.9, None) if row["postprocess_mode"] == "external" else (0.9,)
    if _num(row["eval_conf_threshold"]) not in allowed:
        raise TableError(f"{name}: eval_conf_threshold = {row['eval_conf_threshold']!r}, expected 0.9")
    if row["matching_mode"] != "closest" or _is_true(row["dedup_gt_planes"]):
        raise TableError(f"{name}: different matching or deduplicated ground truth")
    if row["split"] != split:
        raise TableError(f"{name}: split {row['split']!r}, expected {split!r}")


def _check_run(row: dict[str, str], model: Model, seed: int) -> None:
    name = row["run_name"]
    if not _is_true(row["complete"]):
        raise TableError(f"{name}: training is not marked as complete")
    if model.head == "external":
        if row["protocol"] != model.protocol:
            raise TableError(f"{name}: protocol {row['protocol']!r}, expected {model.protocol!r}")
        if not row["predictions_sha256"]:
            raise TableError(f"{name}: external row has no predictions_sha256")
        return
    if _num(row["seed"]) != seed:
        raise TableError(f"{name}: seed {row['seed']!r}, expected {seed}")
    got = [row["encoder_type"], row["head_type"], _num(row["w_rsd"]), row["protocol"]]
    want = [model.encoder, model.head, model.w_rsd, model.protocol]
    if model.blocks is not None:
        got.append(_num(row["num_oa_layers"]))
        want.append(model.blocks)
    if got != want:
        raise TableError(f"{name}: is {got}, the table declares {want}")


def _only(rows: list[dict[str, str]], what: str) -> dict[str, str] | None:
    if len(rows) > 1:
        raise TableError(f"{what}: {len(rows)} rows, expected one")
    return rows[0] if rows else None


def find_rows(rows, model: Model, table: Table, seed: int, fold: int, gaps: list[str]):
    """Rows of one checkpoint on one dataset: {tolerance: row or None}."""
    dataset = table.dataset.format(f=fold)
    name = model.run_name(seed, fold)
    names = set(model.run_names(seed, fold))
    base = _only(
        [r for r in rows if r["run_name"] in names and r["dataset_name"] == dataset and _num(r["angle_threshold_deg"]) == 1.0],
        f"{name} on {dataset}",
    )
    if base is None:
        gaps.append(f"{table.name}: no evaluation of {name}")
        return dict.fromkeys(table.degrees)
    _check_common(base, model, table.split)
    _check_run(base, model, seed)
    if model.head != "external" and not base["checkpoint_sha256"]:
        raise TableError(f"{name}: no checkpoint SHA")
    found = {1: base}
    for deg in table.degrees:
        if deg == 1:
            continue
        if model.head == "external":
            deg_name = base["run_name"].removesuffix("_1deg") + f"_{deg}deg"
            row = _only(
                [
                    r
                    for r in rows
                    if r["run_name"] == deg_name
                    and r["predictions_sha256"] == base["predictions_sha256"]
                    and r["dataset_name"] == dataset
                    and _num(r["angle_threshold_deg"]) == deg
                    and not _is_true(r["dedup_gt_planes"])
                ],
                f"{name} at {deg} degrees on {dataset}",
            )
        else:
            # Same weights, same data and same post-processing, only the tolerance changes.
            row = _only(
                [
                    r
                    for r in rows
                    if r["checkpoint_sha256"] == base["checkpoint_sha256"]
                    and r["dataset_name"] == dataset
                    and _num(r["angle_threshold_deg"]) == deg
                    and postprocess_of(r) == postprocess_of(base)
                    and not _is_true(r["dedup_gt_planes"])
                ],
                f"{name} at {deg} degrees on {dataset}",
            )
        if row is None:
            gaps.append(f"{table.name}: {name} has no row at {deg} degrees")
        else:
            _check_common(row, model, table.split)
            if row["filtered_count"] != base["filtered_count"]:
                raise TableError(f"{name}: different shapes at 1 and {deg} degrees")
        found[deg] = row
    return found


def _index_summaries(root: Path) -> dict[tuple[str, str], Path]:
    out: dict[tuple[str, str], Path] = {}
    for path in root.rglob("summary.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "timestamp_utc" in payload and "run_name" in payload:
            key = (payload["timestamp_utc"], payload["run_name"])
            if key in out:
                raise TableError(f"duplicate summary for {key}: {path} and {out[key]}")
            out[key] = path
    return out


def _reaggregate_row(row: dict[str, str], exclude: tuple[str, ...], summaries: dict[tuple[str, str], Path]) -> dict[str, str]:
    """Recompute filtered metrics from the verified ``summary.json`` excluding ``exclude``."""
    key = (row["timestamp_utc"], row["run_name"])
    summary_path = summaries.get(key)
    if summary_path is None:
        raise TableError(f"{row['run_name']}: missing summary.json for custom category filter")
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    sha = (payload.get("traceability") or {}).get("checkpoint_sha256") or ""
    if sha and sha != row["checkpoint_sha256"]:
        raise TableError(f"{row['run_name']}: summary.json checkpoint_sha256 disagrees with evaluations.csv")
    by_cat = (payload.get("metrics") or {}).get("by_category") or {}
    if not by_cat:
        raise TableError(f"{row['run_name']}: summary.json has no metrics.by_category")

    def _agg(excl: set[str]) -> dict[str, float]:
        cats = [v for k, v in by_cat.items() if k not in excl]
        n = sum(int(c["count"]) for c in cats)
        if n <= 0:
            raise TableError(f"{row['run_name']}: zero shapes left after excluding {sorted(excl)}")
        tp = sum(int(c["total_tp"]) for c in cats)
        fp = sum(int(c["total_fp"]) for c in cats)
        fn = sum(int(c["total_fn"]) for c in cats)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "count": n,
            "mAP_standard": sum(float(c["mAP_standard"]) * int(c["count"]) for c in cats) / n,
            "micro_precision": prec,
            "micro_f1": f1,
            "exact_match_rate": sum(float(c["exact_match_rate"]) * int(c["count"]) for c in cats) / n,
            "fp_per_shape": fp / n,
        }

    # Cross-check: standard exclusion must match the CSV row before trusting the custom slice.
    std = _agg({"cylinder", "revolution"})
    if std["count"] != int(float(row["filtered_count"])) or abs(std["mAP_standard"] - float(row["filtered_mAP_standard"])) > 1e-5:
        raise TableError(f"{row['run_name']}: summary.json by_category disagrees with evaluations.csv")

    custom = _agg(set(exclude))
    out = dict(row)
    out["filtered_count"] = str(custom["count"])
    out["filtered_mAP_standard"] = f"{custom['mAP_standard']:.6f}"
    out["filtered_micro_f1"] = f"{custom['micro_f1']:.6f}"
    out["filtered_micro_precision"] = f"{custom['micro_precision']:.6f}"
    out["filtered_exact_match_rate"] = f"{custom['exact_match_rate']:.6f}"
    out["filtered_fp_per_shape"] = f"{custom['fp_per_shape']:.6f}"
    return out


def collect(rows, table: Table, gaps: list[str], summaries: dict[tuple[str, str], Path] | None = None) -> list[Cell]:
    custom_filter = table.exclude_categories != ("cylinder", "revolution")
    cells = []
    for model in table.models:
        cell = Cell()
        counts = set()
        for seed in model.seeds:
            per_fold = [find_rows(rows, model, table, seed, f, gaps) for f in _folds(table, model)]
            if custom_filter:
                if summaries is None:
                    raise TableError(f"{table.name}: summary index required for exclude_categories={table.exclude_categories}")
                per_fold = [
                    {deg: (_reaggregate_row(r, table.exclude_categories, summaries) if r else None) for deg, r in fold_rows.items()}
                    for fold_rows in per_fold
                ]
            if all(r[1] for r in per_fold):
                counts.add(_total_count(per_fold, table))
            for deg in table.degrees:
                for metric, column in METRICS.items():
                    got = [_num(r[deg][column]) if r[deg] else None for r in per_fold]
                    value = None if None in got else statistics.fmean(got)
                    cell.values.setdefault((deg, metric), {})[seed] = value
        if len(counts) > 1:
            raise TableError(f"{table.name}: {model.label} was evaluated on different shape counts {counts}")
        cell.count = counts.pop() if counts else 0
        cells.append(cell)
    counts = {c.count for c in cells if c.count}
    if len(counts) > 1:
        raise TableError(f"{table.name}: models evaluated on different shape counts {sorted(counts)}")
    return cells


def _folds(table: Table, model: Model) -> tuple[int, ...]:
    return table.folds if "{f}" in model.run else (0,)


def _total_count(per_fold, table: Table) -> int:
    counts = [int(float(r[1]["filtered_count"])) for r in per_fold]
    # Folds with their own test set add up; folds scored on one common test do not.
    return sum(counts) if "{f}" in table.dataset else _same(counts, table.name)


def _same(counts: list[int], name: str) -> int:
    if len(set(counts)) != 1:
        raise TableError(f"{name}: folds evaluated on different shape counts {counts}")
    return counts[0]


def _fmt(value: float, metric: str) -> str:
    if metric == "exact":
        return f"{100 * value:.1f}"
    return f"{value:.2f}" if metric == "fp" else f"{value:.3f}"


def _mean(values: dict[int, float | None], metric: str, spread: bool, pm: str) -> str:
    known = [v for v in values.values() if v is not None]
    if not known:
        return PENDING
    text = _fmt(statistics.fmean(known), metric)
    if spread and len(known) > 1:
        text += f" {pm} {_fmt(statistics.stdev(known), metric)}"
    return text + ("*" if len(known) < len(values) else "")


def _seeds(values: dict[int, float | None], sep: str) -> str:
    return sep.join(
        (PENDING if v is None else _fmt(v, "map")) if s == 0 else f"s{s} {PENDING if v is None else _fmt(v, 'map')}"
        for s, v in values.items()
    )


def render_markdown(table: Table, cells: list[Cell]) -> str:
    d = table.detail
    head = ["Modelo", "Semillas"]
    for deg in table.degrees:
        head += [f"mAP@{deg}° por semilla", f"mAP@{deg}°"]
    head += [f"F1@{d}°", f"Precisión@{d}°", f"Exacta@{d}° (%)", f"FP/fig@{d}°", f"mAP@{d}° All"]
    lines = [f"## {table.title}", "", "| " + " | ".join(head) + " |", "|" + " :--- |" + " ---: |" * (len(head) - 1)]
    for model, cell in zip(table.models, cells):
        done = sum(v is not None for v in cell.values[(1, "map")].values())
        row = [model.label, f"{done}/{len(model.seeds)}"]
        for deg in table.degrees:
            values = cell.values[(deg, "map")]
            row += [_seeds(values, " · "), _mean(values, "map", True, "±")]
        row += [_mean(cell.values[(d, m)], m, False, "±") for m in ("f1", "prec", "exact", "fp", "all")]
        lines.append("| " + " | ".join(row) + " |")
    count = max(c.count for c in cells)
    excl = table.exclude_categories
    excl_es = " ni ".join([", ".join(f"`{c}`" for c in excl[:-1]), f"`{excl[-1]}`"]) if len(excl) > 1 else f"`{excl[0]}`"
    lines += ["", f"n = {count} figuras (sin {excl_es}; `All` las incluye). " + table.note]
    return "\n".join(lines).rstrip() + "\n"


def render_latex(table: Table, cells: list[Cell]) -> str:
    d = table.detail
    head = ["Model", "Seeds"] + [f"mAP@{deg}$^\\circ$" for deg in table.degrees]
    head += [f"F1@{d}$^\\circ$", f"Prec.@{d}$^\\circ$", f"Exact@{d}$^\\circ$ (\\%)", f"FP/shape@{d}$^\\circ$"]
    count = max(c.count for c in cells)
    excl = table.exclude_categories
    excl_en = " and ".join([", ".join(excl[:-1]), excl[-1]]) if len(excl) > 1 else excl[0]
    lines = [
        f"% {table.title_en}, n = {count} shapes ({excl_en} excluded)",
        "\\begin{tabular}{l" + "r" * (len(head) - 1) + "}",
        "\\toprule",
        " & ".join(head) + " \\\\",
        "\\midrule",
    ]
    for model, cell in zip(table.models, cells):
        done = sum(v is not None for v in cell.values[(1, "map")].values())
        row = [model.label_en, f"{done}/{len(model.seeds)}"]
        row += [_mean(cell.values[(deg, "map")], "map", True, "$\\pm$") for deg in table.degrees]
        row += [_mean(cell.values[(d, m)], m, False, "") for m in ("f1", "prec", "exact", "fp")]
        lines.append(" & ".join(row) + " \\\\")
        for deg in table.degrees:
            lines.append(f"% seeds, mAP@{deg}: " + _seeds(cell.values[(deg, "map")], ", "))
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n"


def read_rows(csv_path: Path) -> tuple[list[dict[str, str]], str]:
    text = csv_path.read_bytes().replace(b"\r\n", b"\n")
    rows = list(csv.DictReader(text.decode("utf-8-sig").splitlines()))
    return rows, hashlib.sha256(text).hexdigest()


def build(csv_path: Path, tables=TABLES) -> tuple[dict[str, str], list[str]]:
    """Return {file name: content} and the list of missing evaluations."""
    rows, digest = read_rows(csv_path)
    summaries = _index_summaries(csv_path.parent) if any(t.exclude_categories != ("cylinder", "revolution") for t in tables) else None
    gaps: list[str] = []
    parts: dict[str, str] = {}
    blocks = []
    for table in tables:
        cells = collect(rows, table, gaps, summaries)
        blocks.append(render_markdown(table, cells))
        parts[f"{table.name}.tex"] = render_latex(table, cells)
    state = [f"**BORRADOR: faltan {len(gaps)} evaluaciones** (`{PENDING}`; `*` = media sin todas las semillas)."] if gaps else []
    header = [
        "# Tablas del paper",
        "",
        "Generadas por `scripts/make_tables.py`. No editar a mano.",
        f"Fuente: `evaluations.csv`, SHA-256 (saltos LF) `{digest[:16]}`.",
        *state,
        "",
        "Densas: DBSCAN + mean. Globales: sin agrupar (la tabla de robustez agrega el modo elegido en valid). Confianza > 0.9, distancia 1 % de la diagonal, mAP estándar, "
        "media ± desviación muestral entre semillas.",
        "",
    ]
    parts["tablas.md"] = "\n".join(header) + "\n" + "\n".join(blocks)
    if gaps:
        parts["tablas.md"] += "\n## Evaluaciones que faltan\n\n" + "\n".join(f"- {g}" for g in gaps) + "\n"
        for name in list(parts):
            if name.endswith(".tex"):
                parts[name] = "% DRAFT: evaluations missing, see tablas.md\n" + parts[name]
    return parts, gaps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=CSV_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--allow-incomplete", action="store_true", help="Write a draft with the gaps marked.")
    ap.add_argument("--check", action="store_true", help="Compare with the files on disk, write nothing.")
    args = ap.parse_args(argv)
    try:
        parts, gaps = build(args.csv)
    except TableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for gap in gaps:
        print(f"missing: {gap}", file=sys.stderr)
    if args.check:
        stale = [n for n, text in parts.items() if not (args.out / n).is_file() or (args.out / n).read_text(encoding="utf-8") != text]
        print("out of date: " + ", ".join(stale) if stale else "up to date")
        return 1 if stale else 0
    if gaps and not args.allow_incomplete:
        print("ERROR: evaluations missing, nothing written. Use --allow-incomplete for a draft.", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in parts.items():
        (args.out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(parts)} files in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
