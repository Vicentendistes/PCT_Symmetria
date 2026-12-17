"""Unit and integration tests for Carril 3 refactored models, loss, dataset, and paper configs."""

from __future__ import annotations

from pathlib import Path
import tempfile

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from scipy.optimize import linear_sum_assignment

from src.dataset.SymDataModule import SymDataModule
from src.dataset.SymDataset import SymDataset, collate_dict_batch
from src.dataset.transforms.IdentityTransform import IdentityTransform
from src.dataset.transforms.RandomRotation import RandomRotation
from src.metrics.adapters import evaluate_dense_checkpoint
from src.metrics.postprocess import PostprocessConfig
from src.model.DenseSymmetryNet import DenseSymmetryNet
from src.model.LightningSymmetryModel import (
    LightningSymmetryModel,
    sample_random_so3_matrices,
)
from src.model.encoders.PCT_MHA import MHOA, PCT_MHA
from src.model.losses.SymPointLoss import SymPointLoss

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


def _reference_sym_point_loss(
    points: torch.Tensor,
    pred_normals: torch.Tensor,
    pred_confs: torch.Tensor,
    pred_centers: torch.Tensor,
    gt_normals_list: list[torch.Tensor | None],
    gt_centers: torch.Tensor,
    *,
    w_conf: float = 1.0,
    w_vec: float = 1.0,
    w_cent: float = 1.0,
    w_rsd: float = 0.3,
    conf_from_logits: bool = False,
) -> torch.Tensor:
    """Literal loop reference matching the thesis SymPointLoss."""
    B, N_pred, M, _ = pred_normals.shape
    total_loss = 0.0
    for b in range(B):
        P_obj = points[b]
        P_n = F.normalize(pred_normals[b], dim=-1)
        P_c = pred_confs[b]
        P_cent = pred_centers[b]
        G_raw = gt_normals_list[b]

        if G_raw is None or G_raw.shape[0] == 0:
            zeros = torch.zeros_like(P_c)
            lc = (
                F.binary_cross_entropy_with_logits(P_c, zeros)
                if conf_from_logits
                else F.binary_cross_entropy(P_c, zeros)
            )
            total_loss = total_loss + w_conf * lc
            continue

        G_n = F.normalize(G_raw[:, 0:3], dim=-1)
        G_p = G_raw[:, 3:6]
        K = G_n.shape[0]

        dot = torch.matmul(P_n, G_n.t())
        cost_angle = (1.0 - dot.abs()).mean(dim=0)
        offset_pred = (P_cent.unsqueeze(1) * P_n).sum(dim=-1).mean(dim=0)
        offset_gt = (G_p * G_n).sum(dim=-1)
        cost = cost_angle + 0.5 * (offset_pred.unsqueeze(1) - offset_gt.unsqueeze(0)).abs()
        row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
        matched = row_ind[np.argsort(col_ind)]

        target_conf = torch.zeros_like(P_c)
        target_conf[:, matched] = 1.0
        h, r = float(M), float(K)
        p1, p2 = (h - r) / h, r / h
        weights = (p1 / r) * target_conf + (1.0 - target_conf) * (p2 / h)
        lc = (
            F.binary_cross_entropy_with_logits(P_c, target_conf, weight=weights)
            if conf_from_logits
            else F.binary_cross_entropy(P_c, target_conf, weight=weights)
        )

        P_n_m = P_n[:, matched, :]
        dot_m = (P_n_m * G_n.unsqueeze(0)).sum(dim=-1)
        lv = F.relu(1.0 - dot_m ** 2).mean()

        lcent = torch.norm(P_cent - gt_centers[b].unsqueeze(0).expand(N_pred, 3), p=1, dim=1).mean()

        d_true = ((P_obj.unsqueeze(1) - G_p.unsqueeze(0)) * G_n.unsqueeze(0)).sum(dim=-1)
        P_ref_true = P_obj.unsqueeze(1) - 2.0 * d_true.unsqueeze(-1) * G_n.unsqueeze(0)
        d_pred = ((P_obj - P_cent).unsqueeze(1) * P_n_m).sum(dim=-1)
        P_ref_pred = P_obj.unsqueeze(1) - 2.0 * d_pred.unsqueeze(-1) * P_n_m
        lrsd = F.l1_loss(P_ref_pred, P_ref_true)

        total_loss = total_loss + (w_conf * lc + w_vec * lv + w_cent * lcent + w_rsd * lrsd)

    return total_loss / B


def _write_tiny_h5(path: Path, n_shapes: int = 8, n_points: int = 32) -> None:
    rng = np.random.default_rng(123)
    with h5py.File(path, "w") as f:
        for i in range(n_shapes):
            grp = f.create_group(f"{i:06d}-square-clean")
            pts = rng.normal(size=(n_points, 3)).astype(np.float32)
            grp.create_dataset("points", data=pts)
            if i == 0:
                planes = np.empty((0, 6), dtype=np.float32)
            else:
                k = (i % 3) + 1
                n = rng.normal(size=(k, 3)).astype(np.float32)
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                p = np.zeros((k, 3), dtype=np.float32)
                planes = np.concatenate([n, p], axis=1)
            grp.create_dataset("planar_symmetries", data=planes)
            grp.create_dataset("axis_continue_symmetries", data=np.empty((0, 6), dtype=np.float32))
            grp.create_dataset("axis_discrete_symmetries", data=np.empty((0, 7), dtype=np.float32))


# ---------------------------------------------------------------------------
# 1. Legacy removal & defaults
# ---------------------------------------------------------------------------


def test_legacy_attention_mode_is_completely_removed() -> None:
    with pytest.raises(ValueError, match="standard"):
        MHOA(channels=64, num_heads=4, attention_mode="legacy")
    with pytest.raises(ValueError, match="standard"):
        PCT_MHA(hidden_dim=64, num_oa_layers=2, num_heads=4, attention_mode="legacy")
    with pytest.raises(ValueError, match="standard"):
        DenseSymmetryNet(encoder_type="PCT_MHA", hidden_dim=64, num_oa_layers=2, num_heads=4, mha_attention_mode="legacy")
    with pytest.raises(ValueError, match="standard"):
        LightningSymmetryModel(encoder_type="PCT_MHA", hidden_dim=64, num_oa_layers=2, num_heads=4, mha_attention_mode="legacy")

    m = MHOA(channels=64, num_heads=4)
    assert m.attention_mode == "standard"


# ---------------------------------------------------------------------------
# 2. SDPA exact equivalence & MHOA variants
# ---------------------------------------------------------------------------


def test_mhoa_sdpa_matches_manual_forward_and_backward() -> None:
    torch.manual_seed(7)
    m_manual = MHOA(channels=64, num_heads=4, attention_mode="standard", use_sdpa=False)
    m_sdpa = MHOA(channels=64, num_heads=4, attention_mode="standard", use_sdpa=True)
    m_sdpa.load_state_dict(m_manual.state_dict())

    x1 = torch.randn(3, 64, 48, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = m_manual(x1)
    y2 = m_sdpa(x2)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)

    y1.pow(2).mean().backward()
    y2.pow(2).mean().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)


def test_mhoa_pct_mode_and_no_ffn_ablation() -> None:
    x = torch.randn(2, 64, 32)
    m_pct = MHOA(channels=64, num_heads=4, attention_mode="pct", use_sdpa=False)
    m_noffn = MHOA(channels=64, num_heads=4, attention_mode="standard", ffn_ratio=0)
    assert m_noffn.ffn is None
    assert m_pct(x).shape == x.shape
    assert m_noffn(x).shape == x.shape


# ---------------------------------------------------------------------------
# 3. Vectorized SymPointLoss exact equivalence (dense & global)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_pred", [32, 1])
@pytest.mark.parametrize("conf_from_logits", [False, True])
@pytest.mark.parametrize("w_rsd", [0.3, 0.0])
def test_vectorized_sym_point_loss_matches_reference(
    n_pred: int, conf_from_logits: bool, w_rsd: float
) -> None:
    torch.manual_seed(11)
    B, N_pts, M = 6, 32, 8
    pts = torch.randn(B, N_pts, 3)
    pn1 = F.normalize(torch.randn(B, n_pred, M, 3), dim=-1).detach().requires_grad_(True)
    pc_raw = torch.randn(B, n_pred, M) if conf_from_logits else torch.rand(B, n_pred, M).clamp(0.05, 0.95)
    pc1 = pc_raw.detach().clone().requires_grad_(True)
    pcent1 = torch.randn(B, n_pred, 3, requires_grad=True)

    pn2 = pn1.detach().clone().requires_grad_(True)
    pc2 = pc1.detach().clone().requires_grad_(True)
    pcent2 = pcent1.detach().clone().requires_grad_(True)

    gt_list: list[torch.Tensor | None] = []
    for b in range(B):
        if b == 1:
            gt_list.append(None)
        elif b == 4:
            gt_list.append(torch.empty((0, 6)))
        else:
            k = (b % 3) + 1
            gn = F.normalize(torch.randn(k, 3), dim=-1)
            gp = torch.randn(k, 3) * 0.1
            gt_list.append(torch.cat([gn, gp], dim=1))
    gt_centers = torch.zeros(B, 3)

    l_ref = _reference_sym_point_loss(
        pts, pn1, pc1, pcent1, gt_list, gt_centers,
        w_rsd=w_rsd, conf_from_logits=conf_from_logits,
    )
    l_ref.backward()

    loss_fn = SymPointLoss(w_rsd=w_rsd, conf_from_logits=conf_from_logits)
    l_vec = loss_fn(pts, pn2, pc2, pcent2, gt_list, gt_centers)
    l_vec.backward()

    assert abs(l_ref.item() - l_vec.item()) < 1e-5
    assert torch.allclose(pn1.grad, pn2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(pc1.grad, pc2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(pcent1.grad, pcent2.grad, atol=1e-5, rtol=1e-5)

    # Also verify fast padded tensor API matches identically
    k_max = max(0 if (g is None or g.shape[0] == 0) else g.shape[0] for g in gt_list)
    gt_pad = torch.zeros(B, k_max, 6)
    gt_mask = torch.zeros(B, k_max, dtype=torch.bool)
    for b, g in enumerate(gt_list):
        if g is not None and g.shape[0] > 0:
            gt_pad[b, : g.shape[0]] = g
            gt_mask[b, : g.shape[0]] = True
    l_pad = loss_fn(pts, pn2.detach(), pc2.detach(), pcent2.detach(), gt_centers=gt_centers, gt_padded=gt_pad, gt_mask=gt_mask)
    assert abs(l_vec.item() - l_pad.item()) < 1e-6


# ---------------------------------------------------------------------------
# 4. Modular encoders x heads matrix (dense, global, query_attn)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoder_type", ["PCT", "PCT_TNet", "PCT_MultiScale", "PCT_MHA", "PointNetDense", "PointNet"])
@pytest.mark.parametrize("head_type", ["dense", "global", "query_attn"])
def test_modular_encoder_head_combinations(encoder_type: str, head_type: str) -> None:
    B, N, M = 2, 32, 8
    x = torch.randn(B, 3, N)
    net = DenseSymmetryNet(
        encoder_type=encoder_type,
        head_type=head_type,
        M_symmetries=M,
        hidden_dim=32,
        num_oa_layers=2,
        num_heads=4,
        use_conf_logits=True,
        query_head_dim=32,
        query_head_heads=4,
        query_head_layers=1,
    )
    pn, pc, pcent = net(x)
    expected_n = N if head_type == "dense" else 1
    assert pn.shape == (B, expected_n, M, 3)
    assert pc.shape == (B, expected_n, M)
    assert pcent.shape == (B, expected_n, 3)
    norms = torch.linalg.norm(pn, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    loss = pn.pow(2).mean() + pc.pow(2).mean() + pcent.pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for AMP fp16 test")
def test_cuda_amp_fp16_keeps_head_outputs_and_loss_fp32() -> None:
    device = torch.device("cuda")
    model = LightningSymmetryModel(
        encoder_type="PCT_MHA",
        head_type="dense",
        hidden_dim=64,
        num_oa_layers=2,
        num_heads=4,
        amount_of_plane_normals_predicted=8,
        use_conf_logits=True,
        mha_use_sdpa=True,
    ).to(device)
    pts = torch.randn(2, 32, 3, device=device)
    gt_pad = torch.zeros(2, 2, 6, device=device)
    gt_pad[:, :, 0] = 1.0
    gt_mask = torch.ones(2, 2, dtype=torch.bool, device=device)

    with torch.amp.autocast("cuda", dtype=torch.float16):
        pn, pc, pcent = model.net(pts.transpose(1, 2))
        loss = model.loss_fn(pts, pn, pc, pcent, gt_padded=gt_pad, gt_mask=gt_mask)

    assert pn.dtype == torch.float32
    assert pc.dtype == torch.float32
    assert pcent.dtype == torch.float32
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Lightning mixed-precision test")
@pytest.mark.parametrize("precision", ["16-mixed", "bf16-mixed"])
def test_lightning_mixed_precision_with_grad_clip_disables_fused_adamw_safely(precision: str) -> None:
    import lightning

    if precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
        pytest.skip("GPU does not support bf16")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for split in ("train.h5", "valid.h5"):
            _write_tiny_h5(tmp_path / split, n_shapes=4, n_points=32)

        model = LightningSymmetryModel(
            encoder_type="PCT_MHA",
            hidden_dim=32,
            num_oa_layers=1,
            num_heads=4,
            amount_of_plane_normals_predicted=8,
            use_conf_logits=True,
            fused_optimizer=True,
        )
        dm = SymDataModule(dataset_path=str(tmp_path), batch_size=2, n_workers=0, pin_memory=False)
        trainer = lightning.Trainer(
            accelerator="gpu",
            devices=[0],
            precision=precision,
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=0,
            gradient_clip_val=1.0,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model, datamodule=dm)
        dm.teardown("fit")


# ---------------------------------------------------------------------------
# 5. Real E20 checkpoint compatibility + Global head evaluator integration
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_E20_CKPT.exists(), reason="Local E20 checkpoint not present")
def test_real_e20_checkpoint_loads_strict_and_sdpa_matches_manual() -> None:
    model_sdpa = LightningSymmetryModel.load_from_checkpoint(str(REAL_E20_CKPT), map_location="cpu").eval()
    model_manual = LightningSymmetryModel.load_from_checkpoint(
        str(REAL_E20_CKPT), map_location="cpu", mha_use_sdpa=False
    ).eval()

    torch.manual_seed(0)
    pts = torch.randn(1, 3, 64)
    with torch.inference_mode():
        n1, c1, p1 = model_sdpa(pts)
        n2, c2, p2 = model_manual(pts)

    assert torch.allclose(n1, n2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(c1, c2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(p1, p2, atol=1e-4, rtol=1e-4)


def test_global_head_checkpoint_works_with_unified_evaluator() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        h5_path = tmp_path / "test.h5"
        _write_tiny_h5(h5_path, n_shapes=4, n_points=32)

        model = LightningSymmetryModel(
            encoder_type="PointNet",
            head_type="global",
            amount_of_plane_normals_predicted=8,
            use_conf_logits=True,
        )
        ckpt_path = tmp_path / "pointnet_global_fair.ckpt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": "2.1.2",
            },
            ckpt_path,
        )

        res = evaluate_dense_checkpoint(
            ckpt_path,
            h5_path,
            post_config=PostprocessConfig(mode="none", conf_threshold=0.01),
            eval_kwargs={"angle_threshold_deg": 1.0, "epsilon_rate": 0.01},
            device_str="cpu",
            batch_size=2,
            workers=0,
            show_progress=False,
        )
        assert len(res.records) == 4


# ---------------------------------------------------------------------------
# 6. RandomRotation SO(3) & PID-safe multiprocess SymDataset / SymDataModule
# ---------------------------------------------------------------------------


def test_random_rotation_produces_valid_so3_matrices() -> None:
    rot = RandomRotation()
    R = rot._get_random_rotation_matrix(torch.device("cpu"))
    assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-5)
    assert abs(torch.linalg.det(R).item() - 1.0) < 1e-5

    R_batch = sample_random_so3_matrices(16, torch.device("cpu"))
    eye = torch.eye(3).unsqueeze(0).expand(16, 3, 3)
    assert torch.allclose(torch.bmm(R_batch, R_batch.transpose(1, 2)), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R_batch), torch.ones(16), atol=1e-5)


def test_sym_datamodule_multiprocess_preload_and_deterministic_val() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for split in ("train.h5", "valid.h5", "test.h5"):
            _write_tiny_h5(tmp_path / split, n_shapes=8, n_points=32)

        # 1. PID-safe multiprocess workers (n_workers=2) even after accessing item 0 in main process
        dm = SymDataModule(
            dataset_path=str(tmp_path),
            batch_size=4,
            transform=RandomRotation(),
            val_transform=IdentityTransform(),
            n_workers=2,
            pin_memory=False,
        )
        dm.setup("fit")
        # Deliberately open HDF5 handle in parent before spawning workers to verify __getstate__ safety
        _ = dm.train_dataset[0]
        train_batches = list(dm.train_dataloader())
        val_batches_1 = list(dm.val_dataloader())
        val_batches_2 = list(dm.val_dataloader())
        dm.teardown("fit")

        assert len(train_batches) == 2
        assert train_batches[0]["points"].shape == (4, 32, 3)
        # Deterministic validation: identical across epochs
        assert torch.equal(val_batches_1[0]["points"], val_batches_2[0]["points"])

        # 2. RAM preload mode
        ds_ram = SymDataset(str(tmp_path / "train.h5"), transform=IdentityTransform(), preload_ram=True)
        batch = collate_dict_batch([ds_ram[i] for i in range(4)])
        assert batch["points"].shape == (4, 32, 3)
        assert batch["planar_mask"].dtype == torch.bool


# ---------------------------------------------------------------------------
# 7. Clean configs/paper YAML validation
# ---------------------------------------------------------------------------


def test_all_paper_configs_are_valid_and_legacy_free() -> None:
    paper_dir = REPO_ROOT / "configs" / "paper"
    yamls = sorted(paper_dir.rglob("*.yaml"))
    assert len(yamls) >= 12

    for path in yamls:
        raw_text = path.read_text(encoding="utf-8")
        assert '"legacy"' not in raw_text and "'legacy'" not in raw_text
        cfg = yaml.safe_load(raw_text)
        assert "model" in cfg and "data" in cfg and "trainer" in cfg
        if path.parent.name in ("core", "ablations"):
            # Instantiate LightningSymmetryModel directly from YAML model kwargs
            m = LightningSymmetryModel(**cfg["model"])
            assert m.hparams.mha_attention_mode in ("standard", "pct")
            # Validate finalized T0-0 efficiency defaults
            assert cfg["trainer"]["precision"] == "16-mixed", f"{path.name}: expected 16-mixed"
            eff_bs = cfg["data"]["batch_size"] * cfg["trainer"]["accumulate_grad_batches"]
            assert eff_bs == 64, f"{path.name}: expected effective batch size 64, got {eff_bs}"
            assert cfg["data"]["preload_ram"] is True
            assert cfg["data"]["n_workers"] == 0
            if "no_rot" in path.stem:
                assert cfg["model"]["gpu_random_rotation"] is False
            else:
                assert cfg["model"]["gpu_random_rotation"] is True
