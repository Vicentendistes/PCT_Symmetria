"""Each comparison of the paper must change one thing between its two configs.

Any other difference has to be written here with its reason, so a confounded
comparison is a visible decision and not an accident.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1] / "configs" / "paper"

L14_01, L14_03 = "core/pct_mha_l14_rsd01", "core/pct_mha_l14_rsd03"
L14_0, L6 = "core/pct_mha_l14_no_rsd", "core/pct_mha_l6_rsd01"
PND, PNG = "core/pointnet_dense", "core/pointnet_global_fair"
ABL, DIAG, FT = "ablations/", "diagnostics/i10_", "finetune/e20_shapenet_"

# (config A, config B) -> the only keys that may differ.
SINGLE_DIFF = {
    (L14_01, L14_03): {"model.w_rsd"},
    (L14_01, L14_0): {"model.w_rsd"},
    (L14_01, L6): {"model.num_oa_layers"},
    (L6, ABL + "pct_mha_l6_global_head"): {"model.head_type"},
    (ABL + "pct_mha_l6_global_head", ABL + "pct_mha_l6_global_no_offset"): {"model.mha_use_offset"},
    (ABL + "pct_mha_l6_global_head", ABL + "pct_mha_l6_global_no_share_qk"): {"model.mha_share_qk"},
    (ABL + "pct_mha_l6_global_head", ABL + "pct_mha_l6_global_h1"): {"model.num_heads"},
    (ABL + "pct_mha_l6_global_head", ABL + "pct_mha_l6_global_maxpool"): {"model.encoder_pooling"},
    (L14_03, ABL + "pct_mha_l14_global_head"): {"model.head_type"},
    (FT + "ft", "finetune/l14_global_shapenet_ft"): {"model.head_type"},
    (L6, ABL + "pct_mha_l6_no_ffn"): {"model.mha_ffn_ratio"},
    (L14_03, ABL + "pct_mha_l14_rsd03_no_rot"): {"model.gpu_random_rotation"},
    (PND, ABL + "pointnet_dense_param_matched"): {"model.pointnet_width_scale"},
    (PND, ABL + "pointnet_dense_weighted_pool"): {"model.encoder_pooling"},
    (PNG, ABL + "pointnet_global_weighted_pool"): {"model.encoder_pooling"},
    (L14_01, DIAG + "e16_ctrl"): {"model.lr_schedule_epochs"},
    (DIAG + "e16_ctrl", DIAG + "e16_warmup5"): {"model.warmup_epochs"},
    (DIAG + "e16_ctrl", DIAG + "e16_lr5e5"): {"model.learning_rate"},
    (DIAG + "e16_warmup5", DIAG + "e16_lr2e4_warmup5"): {"model.learning_rate"},
}

# One idea, but it needs more than one key.
ONE_FACTOR_SEVERAL_KEYS = {
    # The query head brings its own sizes.
    (L14_03, ABL + "pct_mha_l14_query_head"): {
        "model.head_type",
        "model.query_head_dim",
        "model.query_head_heads",
        "model.query_head_layers",
    },
    # Without lr_schedule_epochs the cosine already spans the 200 epochs (see e16_ctrl).
    (L14_03, DIAG + "e20_warmup5"): {"model.warmup_epochs", "model.lr_schedule_epochs"},
    # Fair 1:1 encoder swap vs L6-global (same w_rsd=0.1, lr=1e-4, head_type=global, global_dim=256).
    (ABL + "pct_mha_l6_global_head", ABL + "pointnext_b_global"): {
        "model.encoder_type",
        "model.encoder_kwargs.variant",
        "model.encoder_kwargs.k_neighbors",
        "model.encoder_kwargs.sampling_mode",
        "model.encoder_kwargs.use_knn",
        "model.encoder_kwargs.global_proj_dim",
        "model.hidden_dim",
        "model.num_oa_layers",
        "model.num_heads",
        "model.mha_attention_mode",
        "model.mha_use_sdpa",
    },
}

# More than one factor changes: the difference in mAP cannot be assigned to one of them.
KNOWN_CONFOUNDED = {
    # Head and learning rate, 3e-4 vs 1e-4 (audit A-2).
    (PND, PNG): {"model.encoder_type", "model.head_type", "model.learning_rate"},
    # Encoder and RSD weight (0.1 vs 0.3).
    (L6, PND): {
        "model.encoder_type",
        "model.w_rsd",
        "model.num_oa_layers",
        "model.num_heads",
        "model.hidden_dim",
        "model.mha_attention_mode",
        "model.mha_use_sdpa",
        "model.pointnet_use_input_tnet",
        "model.pointnet_width_scale",
    },
    # Attention type and batch 32 x 2 instead of 64 (same effective batch).
    (L14_01, ABL + "pct_mha_l14_pct_attn"): {
        "model.mha_attention_mode",
        "model.mha_use_sdpa",
        "data.batch_size",
        "trainer.accumulate_grad_batches",
    },
    # Fine-tuning vs from scratch: also a lower learning rate and shorter training.
    (FT + "scratch", FT + "ft"): {
        "model.learning_rate",
        "trainer.max_epochs",
        "trainer.callbacks.EarlyStopping.patience",
    },
}

# Compared against the published numbers, not against another config of this folder.
NOT_PAIRED = {"baselines/pointnet_global_santelices_hard100k"}

IGNORED = {"trainer.logger.init_args.name"}
MISSING = "<missing>"


def load(name: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / f"{name}.yaml").read_text(encoding="utf-8"))


def flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        items = node.items()
    elif isinstance(node, list) and node and all(isinstance(x, dict) and "class_path" in x for x in node):
        items = [(x["class_path"].rsplit(".", 1)[-1], x.get("init_args", {})) for x in node]
    else:
        return {prefix: node}
    out: dict[str, Any] = {}
    for key, value in items:
        out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return out


def changed_keys(a: dict[str, Any], b: dict[str, Any]) -> set[str]:
    fa, fb = flatten(a), flatten(b)
    keys = {k for k in fa.keys() | fb.keys() if fa.get(k, MISSING) != fb.get(k, MISSING)}
    return keys - IGNORED


ALL_PAIRS = {**SINGLE_DIFF, **ONE_FACTOR_SEVERAL_KEYS, **KNOWN_CONFOUNDED}


@pytest.mark.parametrize("pair", ALL_PAIRS, ids=lambda p: f"{p[0]}->{p[1]}")
def test_config_pairs_single_diff(pair):
    assert changed_keys(load(pair[0]), load(pair[1])) == ALL_PAIRS[pair]


def test_single_diff_pairs_declare_one_key():
    assert all(len(keys) == 1 for keys in SINGLE_DIFF.values())


def test_every_paper_config_is_in_a_pair():
    on_disk = {p.relative_to(ROOT).with_suffix("").as_posix() for p in ROOT.rglob("*.yaml")}
    listed = {name for pair in ALL_PAIRS for name in pair} | NOT_PAIRED
    assert on_disk == listed


def test_second_change_is_detected():
    a, b = load(L14_01), load(L14_03)
    b = copy.deepcopy(b)
    b["trainer"]["callbacks"][0]["init_args"]["patience"] = 10
    b["data"]["batch_size"] = 32
    assert changed_keys(a, b) == {
        "model.w_rsd",
        "data.batch_size",
        "trainer.callbacks.EarlyStopping.patience",
    }
