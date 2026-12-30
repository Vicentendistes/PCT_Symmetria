"""Unit tests for Paper 1 optional ablations: T2-5 no-offset, L14-global FT config, and PointNeXt-B Global."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from src.model.DenseSymmetryNet import DenseSymmetryNet
from src.model.LightningSymmetryModel import LightningSymmetryModel
from src.model.encoders.PCT_MHA import MHOA

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mhoa_use_offset_default_and_disabled() -> None:
    torch.manual_seed(0)
    blk_default = MHOA(channels=32, num_heads=4, use_sdpa=False)
    blk_offset = MHOA(channels=32, num_heads=4, use_sdpa=False, use_offset=True)
    blk_no_offset = MHOA(channels=32, num_heads=4, use_sdpa=False, use_offset=False)

    blk_offset.load_state_dict(blk_default.state_dict())
    blk_no_offset.load_state_dict(blk_default.state_dict())
    blk_default.eval()
    blk_offset.eval()
    blk_no_offset.eval()

    x = torch.randn(2, 32, 24)
    with torch.no_grad():
        y_default = blk_default(x)
        y_offset = blk_offset(x)
        y_no_offset = blk_no_offset(x)

    # Default path must be bit-identical to explicit use_offset=True
    assert torch.equal(y_default, y_offset)
    # Disabling offset (x_norm - x_r -> x_r) changes the output while preserving shape & finiteness
    assert y_no_offset.shape == x.shape
    assert torch.isfinite(y_no_offset).all()
    assert not torch.allclose(y_offset, y_no_offset, atol=1e-4)


def test_t25_no_offset_model_and_config_parity() -> None:
    cfg_base = yaml.safe_load(
        (REPO_ROOT / "configs/paper/ablations/pct_mha_l6_global_head.yaml").read_text(encoding="utf-8")
    )
    cfg_no_off = yaml.safe_load(
        (REPO_ROOT / "configs/paper/ablations/pct_mha_l6_global_no_offset.yaml").read_text(encoding="utf-8")
    )

    m_base = dict(cfg_base["model"])
    m_no_off = dict(cfg_no_off["model"])
    assert m_no_off.pop("mha_use_offset") is False
    assert m_no_off == m_base

    model = LightningSymmetryModel(**cfg_no_off["model"])
    assert model.hparams.mha_use_offset is False
    assert all(oa.use_offset is False for oa in model.net.encoder.oa_layers)

    x = torch.randn(2, 3, 64)
    n, c, cent = model.net(x)
    assert n.shape == (2, 1, 32, 3)
    assert c.shape == (2, 1, 32)
    assert cent.shape == (2, 1, 3)


def test_l14_global_shapenet_ft_config_matches_e20_protocol() -> None:
    cfg_e20 = yaml.safe_load(
        (REPO_ROOT / "configs/paper/finetune/e20_shapenet_ft.yaml").read_text(encoding="utf-8")
    )
    cfg_l14g = yaml.safe_load(
        (REPO_ROOT / "configs/paper/finetune/l14_global_shapenet_ft.yaml").read_text(encoding="utf-8")
    )

    assert cfg_l14g["trainer"]["max_epochs"] == 80
    assert cfg_l14g["trainer"]["accumulate_grad_batches"] == 2
    assert cfg_l14g["trainer"]["precision"] == "16-mixed"
    assert cfg_l14g["data"]["batch_size"] == 32

    m_e20 = dict(cfg_e20["model"])
    m_l14g = dict(cfg_l14g["model"])
    assert m_e20.pop("head_type") == "dense"
    assert m_l14g.pop("head_type") == "global"
    assert m_l14g == m_e20

    model = LightningSymmetryModel(**cfg_l14g["model"])
    assert model.net.head_type == "global"
    assert model.net.encoder.global_dim == 256


def test_pointnext_b_global_permutation_invariance_and_fair_head() -> None:
    cfg = yaml.safe_load(
        (REPO_ROOT / "configs/paper/ablations/pointnext_b_global.yaml").read_text(encoding="utf-8")
    )
    m = cfg["model"]
    assert m["encoder_type"] == "PointNeXt"
    assert m["head_type"] == "global"
    assert m["w_rsd"] == 0.1
    assert float(m["learning_rate"]) == pytest.approx(1e-4)
    assert m["encoder_kwargs"]["use_knn"] is True
    assert m["encoder_kwargs"]["sampling_mode"] == "fps"
    assert m["encoder_kwargs"]["global_proj_dim"] == 256

    torch.manual_seed(7)
    model = LightningSymmetryModel(**m)
    assert model.net.encoder.global_dim == 256
    # Same GlobalPlaneHead parameter count as PCT-MHA L6-global (in_dim=256)
    l6g = DenseSymmetryNet(encoder_type="PCT_MHA", num_oa_layers=6, head_type="global", use_conf_logits=True)
    assert sum(p.numel() for p in model.net.head.parameters()) == sum(
        p.numel() for p in l6g.head.parameters()
    )

    model.eval()
    # Non-symmetric random cloud with unique distances so FPS tie-breaking is unambiguous
    x = torch.randn(2, 3, 128)
    perm = torch.randperm(128)
    x_perm = x[:, :, perm]

    with torch.no_grad():
        n1, c1, p1 = model.net(x)
        n2, c2, p2 = model.net(x_perm)

    assert n1.shape == (2, 1, 32, 3)
    assert torch.allclose(n1, n2, atol=1e-5)
    assert torch.allclose(c1, c2, atol=1e-5)
    assert torch.allclose(p1, p2, atol=1e-5)

    # Reject dense use_fp=True in this slim port
    with pytest.raises(ValueError, match="use_fp=False"):
        DenseSymmetryNet(encoder_type="PointNeXt", head_type="dense")
