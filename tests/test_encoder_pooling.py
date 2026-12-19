"""Encoder global-pooling option: native defaults, overrides, checkpoint compatibility, traceability."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.model.DenseSymmetryNet import DenseSymmetryNet
from src.model.LightningSymmetryModel import LightningSymmetryModel
from src.model.encoders.pooling import VALID_POOLINGS, global_pool

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_E20_CKPT = (
    REPO_ROOT
    / "logs"
    / "relela"
    / "ablation-E20-mha-standard-hard100k-rsd03"
    / "version_1"
    / "checkpoints"
    / "best-epoch=195-val_loss=0.00538.ckpt"
)

PCT_FAMILY = ("PCT", "PCT_TNet", "PCT_MultiScale", "PCT_MHA")
POINTNETS = ("PointNetDense", "PointNet")
NATIVE = {**{e: "weighted" for e in PCT_FAMILY}, **{e: "max" for e in POINTNETS}}

_SMALL = dict(M_symmetries=4, hidden_dim=32, num_oa_layers=2, num_heads=4, pointnet_width_scale=0.125)


def _net(encoder_type: str, **kw) -> DenseSymmetryNet:
    torch.manual_seed(0)
    return DenseSymmetryNet(encoder_type=encoder_type, **{**_SMALL, **kw})


def _has_sw_params(module: torch.nn.Module) -> bool:
    return any(".sw_pooling." in k for k in module.state_dict())


@pytest.mark.parametrize("encoder_type", PCT_FAMILY + POINTNETS)
def test_each_encoder_keeps_its_native_pooling_by_default(encoder_type):
    net = _net(encoder_type)
    assert net.encoder.pooling == NATIVE[encoder_type]
    assert net.encoder_pooling == NATIVE[encoder_type]
    # Learnable weighted pooling exists only when it is the effective mode.
    assert _has_sw_params(net) == (NATIVE[encoder_type] == "weighted")


@pytest.mark.parametrize("encoder_type", PCT_FAMILY + POINTNETS)
def test_native_default_state_dict_is_identical_to_explicit_native(encoder_type):
    """Default (None) must rebuild exactly the historical network: same keys and same shapes."""
    default_sd = _net(encoder_type).state_dict()
    explicit_sd = _net(encoder_type, encoder_pooling=NATIVE[encoder_type]).state_dict()
    assert list(default_sd) == list(explicit_sd)
    assert all(default_sd[k].shape == explicit_sd[k].shape for k in default_sd)


@pytest.mark.parametrize("encoder_type", PCT_FAMILY + POINTNETS)
@pytest.mark.parametrize("pooling", VALID_POOLINGS)
@pytest.mark.parametrize("head_type", ["dense", "global"])
def test_every_pooling_override_runs_forward_and_backward(encoder_type, pooling, head_type):
    net = _net(encoder_type, encoder_pooling=pooling, head_type=head_type)
    assert net.encoder_pooling == pooling
    assert _has_sw_params(net) == (pooling == "weighted")
    x = torch.randn(2, 3, 32)
    pn, pc, pcent = net(x)
    n_pred = 32 if head_type == "dense" else 1
    assert pn.shape == (2, n_pred, 4, 3)
    (pn.pow(2).mean() + pc.pow(2).mean() + pcent.pow(2).mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


@pytest.mark.parametrize("encoder_type", ["PCT_MHA", "PointNetDense"])
def test_invalid_pooling_fails_loudly_instead_of_falling_back(encoder_type):
    with pytest.raises(ValueError, match="pooling must be one of"):
        _net(encoder_type, encoder_pooling="maxx")


def test_parameter_free_poolings_match_reference_reductions():
    feats = torch.randn(3, 5, 7)
    assert torch.equal(global_pool(feats, "max"), feats.max(dim=2).values)
    assert torch.allclose(global_pool(feats, "mean"), feats.mean(dim=2))
    with pytest.raises(RuntimeError):
        global_pool(feats, "weighted", None)


@pytest.mark.parametrize("encoder_type,expected", [("PCT_MHA", "weighted"), ("PointNetDense", "max")])
def test_lightning_hparams_record_effective_pooling_never_none(encoder_type, expected):
    model = LightningSymmetryModel(
        encoder_type=encoder_type, amount_of_plane_normals_predicted=4, hidden_dim=32, num_oa_layers=2,
        num_heads=4, pointnet_width_scale=0.125,
    )
    assert model.hparams["encoder_pooling"] == expected


def test_old_style_checkpoint_without_pooling_hparam_loads_strict(tmp_path):
    """Thesis checkpoints have no `encoder_pooling` key: they must load strictly with native pooling."""
    torch.manual_seed(0)
    model = LightningSymmetryModel(
        encoder_type="PCT_MHA", amount_of_plane_normals_predicted=4, hidden_dim=32, num_oa_layers=2, num_heads=4,
    )
    hp = dict(model.hparams)
    hp.pop("encoder_pooling")
    ckpt = tmp_path / "old_style.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": hp, "pytorch-lightning_version": "2.0.0"}, ckpt)

    loaded = LightningSymmetryModel.load_from_checkpoint(str(ckpt), map_location="cpu", strict=True).eval()
    assert loaded.hparams["encoder_pooling"] == "weighted"
    x = torch.randn(1, 3, 32)
    model.eval()
    with torch.inference_mode():
        for a, b in zip(model(x), loaded(x)):
            assert torch.equal(a, b)


def test_non_native_pooling_round_trips_through_a_checkpoint(tmp_path):
    torch.manual_seed(0)
    model = LightningSymmetryModel(
        encoder_type="PointNetDense", amount_of_plane_normals_predicted=4, pointnet_width_scale=0.125,
        encoder_pooling="weighted",
    )
    ckpt = tmp_path / "pn_weighted.ckpt"
    torch.save(
        {"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams), "pytorch-lightning_version": "2.0.0"},
        ckpt,
    )
    loaded = LightningSymmetryModel.load_from_checkpoint(str(ckpt), map_location="cpu", strict=True)
    assert loaded.hparams["encoder_pooling"] == "weighted"
    assert _has_sw_params(loaded)


@pytest.mark.skipif(not REAL_E20_CKPT.exists(), reason="Local E20 checkpoint not present")
def test_real_e20_checkpoint_loads_strict_with_native_weighted_pooling():
    raw = torch.load(str(REAL_E20_CKPT), map_location="cpu", weights_only=False)
    assert "encoder_pooling" not in raw["hyper_parameters"]
    assert any(k.startswith("net.encoder.sw_pooling.") for k in raw["state_dict"])

    model = LightningSymmetryModel.load_from_checkpoint(str(REAL_E20_CKPT), map_location="cpu", strict=True)
    assert model.hparams["encoder_pooling"] == "weighted"
    assert model.net.encoder.pooling == "weighted"
