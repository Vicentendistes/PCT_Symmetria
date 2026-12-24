"""Unit tests for the PointNet family and local/graph/equivariant encoders (Carril 7, Phase 2)."""

from __future__ import annotations

import pytest
import torch

from src.model.DenseSymmetryNet import DenseSymmetryNet
from src.model.LightningSymmetryModel import (
    LightningSymmetryModel,
    sample_random_so3_matrices,
)
from src.model.encoders.point_ops import (
    UmbrellaRepSurf,
    ball_query,
    farthest_point_sample,
    index_points,
    knn_indices,
    subsample_points,
    three_nn_interpolate,
)

# Small fast configurations for CPU unit tests
SCALAR_ENCODER_SPECS = [
    ("ResPointNet", dict(depth=2, hidden_dim=32, ffn_ratio=2, global_context="none")),
    ("ResPointNet", dict(depth=2, hidden_dim=32, ffn_ratio=2, global_context="gc_concat")),
    ("ResPointNet", dict(depth=2, hidden_dim=32, ffn_ratio=2, global_context="gc_film")),
    ("ResPointNet", dict(depth=2, hidden_dim=32, ffn_ratio=2, global_context="isab", isab_inducing=8, isab_heads=4)),
    ("DGCNN", dict(channels=[16, 16, 32], emb_dim=32, point_dim=32, k_neighbors=8, dynamic_graph=True)),
    ("DGCNN", dict(channels=[16, 16, 32], emb_dim=32, point_dim=32, k_neighbors=8, dynamic_graph=False)),
    ("PointNetPP", dict(variant="ssg", sampling_mode="prefix", global_dim=64, point_dim=32)),
    ("PointNetPP", dict(variant="msg", sampling_mode="prefix", global_dim=64, point_dim=32)),
    ("PointNeXt", dict(variant="S", c_init=8, k_neighbors=8, sampling_mode="prefix", point_dim=32)),
    ("PointNeXt", dict(variant="B", c_init=8, k_neighbors=8, sampling_mode="prefix", use_knn=True, point_dim=32)),
    ("PointMLP", dict(variant="elite", k_neighbors=8, sampling_mode="prefix", point_dim=32)),
    ("PointMetaBase", dict(variant="S", c_init=8, k_neighbors=8, sampling_mode="prefix", point_dim=32)),
]


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch geometric primitives
# ---------------------------------------------------------------------------


def test_point_ops_shapes_and_semantics() -> None:
    torch.manual_seed(0)
    B, N = 2, 48
    xyz = torch.randn(B, 3, N)

    idx_knn = knn_indices(xyz, k=8)
    assert idx_knn.shape == (B, N, 8)
    # Closest neighbor of each point is itself (distance 0)
    arange = torch.arange(N).unsqueeze(0).expand(B, N)
    assert torch.equal(idx_knn[:, :, 0], arange)

    idx_noself = knn_indices(xyz, k=8, exclude_self=True)
    assert not torch.any(idx_noself[:, :, 0] == arange)

    for mode in ("fps", "prefix", "random"):
        sub = subsample_points(xyz, 16, mode=mode)
        assert sub.shape == (B, 16)
        assert sub.min() >= 0 and sub.max() < N

    # Greedy FPS must produce unique indices and match farthest_point_sample
    fps_idx = farthest_point_sample(xyz, 16, deterministic=True)
    for b in range(B):
        assert len(set(fps_idx[b].tolist())) == 16

    centroids = index_points(xyz, fps_idx)
    bq = ball_query(xyz, centroids, radius=0.8, nsample=8)
    assert bq.shape == (B, 16, 8)

    feat_coarse = torch.randn(B, 12, 16)
    interp = three_nn_interpolate(xyz, centroids, feat_coarse)
    assert interp.shape == (B, 12, N)
    assert torch.isfinite(interp).all()

    repsurf = UmbrellaRepSurf(k_neighbors=8, out_channels=10)
    surf = repsurf(xyz)
    assert surf.shape == (B, 10, N)
    assert torch.isfinite(surf).all()


# ---------------------------------------------------------------------------
# 2. All scalar encoders x heads (global, dense, query_attn) + RepSurf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoder_type,enc_kw", SCALAR_ENCODER_SPECS)
@pytest.mark.parametrize("head_type", ["global", "dense", "query_attn"])
def test_scalar_pointnet_family_forward_and_backward(
    encoder_type: str,
    enc_kw: dict,
    head_type: str,
) -> None:
    torch.manual_seed(42)
    B, N, M = 2, 32, 8
    x = torch.randn(B, 3, N)
    net = DenseSymmetryNet(
        encoder_type=encoder_type,
        head_type=head_type,
        M_symmetries=M,
        use_conf_logits=True,
        query_head_dim=32,
        query_head_heads=4,
        query_head_layers=1,
        encoder_kwargs=enc_kw,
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
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize(
    "encoder_type,enc_kw",
    [
        ("ResPointNet", dict(depth=2, hidden_dim=32, ffn_ratio=2, use_repsurf=True)),
        ("DGCNN", dict(channels=[16, 32], emb_dim=32, point_dim=32, k_neighbors=8, use_repsurf=True)),
        ("PointNeXt", dict(variant="S", c_init=8, k_neighbors=8, sampling_mode="prefix", use_repsurf=True)),
        ("PointMetaBase", dict(variant="S", c_init=8, k_neighbors=8, sampling_mode="prefix", use_repsurf=True)),
    ],
)
def test_repsurf_plugin_integrates_cleanly(encoder_type: str, enc_kw: dict) -> None:
    x = torch.randn(2, 3, 32)
    net = DenseSymmetryNet(
        encoder_type=encoder_type,
        head_type="global",
        M_symmetries=4,
        use_conf_logits=True,
        encoder_kwargs=enc_kw,
    )
    pn, pc, pcent = net(x)
    assert pn.shape == (2, 1, 4, 3)
    (pn.pow(2).mean() + pc.pow(2).mean() + pcent.pow(2).mean()).backward()


# ---------------------------------------------------------------------------
# 3. Permutation invariance of global features
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "encoder_type,enc_kw",
    [
        ("ResPointNet", dict(depth=2, hidden_dim=32, ffn_ratio=2, global_context="gc_film")),
        ("ResPointNet", dict(depth=2, hidden_dim=32, ffn_ratio=2, global_context="isab", isab_inducing=8, isab_heads=4)),
        ("DGCNN", dict(channels=[16, 32], emb_dim=32, point_dim=32, k_neighbors=8, dynamic_graph=True)),
        ("PointNetPP", dict(variant="ssg", sampling_mode="fps", global_dim=64, point_dim=32)),
        ("PointNeXt", dict(variant="S", c_init=8, k_neighbors=8, sampling_mode="fps", point_dim=32)),
        ("PointMLP", dict(variant="elite", k_neighbors=8, sampling_mode="fps", point_dim=32)),
        ("PointMetaBase", dict(variant="S", c_init=8, k_neighbors=8, sampling_mode="fps", point_dim=32)),
    ],
)
def test_global_feature_is_permutation_invariant(encoder_type: str, enc_kw: dict) -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 3, 32)
    perm = torch.randperm(32)
    x_perm = x[:, :, perm]

    net = DenseSymmetryNet(
        encoder_type=encoder_type,
        head_type="global",
        M_symmetries=4,
        use_conf_logits=True,
        encoder_kwargs=enc_kw,
    ).eval()

    with torch.inference_mode():
        g1 = net.encoder.encode(x).get_global_feature()
        g2 = net.encoder.encode(x_perm).get_global_feature()
    assert torch.allclose(g1, g2, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Exact O(3) / SO(3) equivariance of Vector Neurons + VNDensePlaneHead
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "encoder_type,enc_kw",
    [
        ("VN_PointNet", dict(hidden_dim=32)),
        ("VN_DGCNN", dict(channels=[8, 16], emb_dim=32, k_neighbors=8, dynamic_graph=True)),
    ],
)
def test_vector_neurons_exact_o3_equivariance_and_backward(
    encoder_type: str,
    enc_kw: dict,
) -> None:
    torch.manual_seed(13)
    B, N, M = 2, 24, 6
    x = torch.randn(B, 3, N)
    net = DenseSymmetryNet(
        encoder_type=encoder_type,
        head_type="vn_dense",
        M_symmetries=M,
        use_conf_logits=True,
        encoder_kwargs=enc_kw,
    )

    # Check backward in train mode first
    pn_tr, pc_tr, pcent_tr = net(x)
    assert pn_tr.shape == (B, N, M, 3)
    assert pc_tr.shape == (B, N, M)
    assert pcent_tr.shape == (B, N, 3)
    (pn_tr.pow(2).mean() + pc_tr.pow(2).mean() + pcent_tr.pow(2).mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)

    # Check exact SO(3) rotation AND reflection (O(3)) equivariance in eval mode
    net.eval()
    R = sample_random_so3_matrices(B, x.device)  # (B, 3, 3)
    # Build a reflection matrix S = R @ diag(-1, 1, 1) (det = -1, in O(3) \ SO(3))
    refl = torch.diag(torch.tensor([-1.0, 1.0, 1.0])).unsqueeze(0).expand(B, 3, 3)
    S = torch.bmm(R, refl)

    with torch.inference_mode():
        pn_0, pc_0, pcent_0 = net(x)
        for Q in (R, S):
            x_rot = torch.bmm(Q, x)  # (B, 3, N)
            pn_rot, pc_rot, pcent_rot = net(x_rot)

            # Expected rotated normals: (B, N, M, 3) @ Q^T
            pn_expected = torch.einsum("bij,bnmj->bnmi", Q, pn_0)
            pcent_expected = torch.einsum("bij,bnj->bni", Q, pcent_0)

            assert torch.allclose(pn_rot, pn_expected, atol=1e-4, rtol=1e-4)
            assert torch.allclose(pcent_rot, pcent_expected, atol=1e-4, rtol=1e-4)
            assert torch.allclose(pc_rot, pc_0, atol=1e-4, rtol=1e-4)


def test_vn_dense_head_rejects_scalar_encoder() -> None:
    with pytest.raises(ValueError, match="Vector Neurons"):
        DenseSymmetryNet(encoder_type="DGCNN", head_type="vn_dense")


# ---------------------------------------------------------------------------
# 5. Checkpoint round-trip & CUDA 16-mixed stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "encoder_type,head_type,enc_kw",
    [
        ("DGCNN", "global", dict(channels=[16, 32], emb_dim=32, point_dim=32, k_neighbors=8)),
        ("PointNeXt", "global", dict(variant="S", c_init=8, k_neighbors=8, sampling_mode="prefix")),
        ("VN_DGCNN", "vn_dense", dict(channels=[8, 16], emb_dim=32, k_neighbors=8)),
    ],
)
def test_lightning_checkpoint_roundtrip_with_encoder_kwargs(
    tmp_path,
    encoder_type: str,
    head_type: str,
    enc_kw: dict,
) -> None:
    torch.manual_seed(0)
    model = LightningSymmetryModel(
        encoder_type=encoder_type,
        head_type=head_type,
        amount_of_plane_normals_predicted=6,
        use_conf_logits=True,
        encoder_kwargs=enc_kw,
    ).eval()
    ckpt = tmp_path / f"{encoder_type}.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": "2.1.2",
        },
        ckpt,
    )
    loaded = LightningSymmetryModel.load_from_checkpoint(str(ckpt), map_location="cpu", strict=True).eval()
    x = torch.randn(1, 3, 32)
    with torch.inference_mode():
        for a, b in zip(model(x), loaded(x)):
            assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for AMP fp16 test")
@pytest.mark.parametrize(
    "encoder_type,head_type,enc_kw",
    [
        ("ResPointNet", "global", dict(depth=2, hidden_dim=32, ffn_ratio=2, global_context="gc_film")),
        ("DGCNN", "global", dict(channels=[16, 32], emb_dim=32, point_dim=32, k_neighbors=8)),
        ("PointNeXt", "global", dict(variant="B", c_init=16, k_neighbors=8, sampling_mode="prefix")),
        ("PointMetaBase", "global", dict(variant="B", c_init=16, k_neighbors=8, sampling_mode="prefix")),
        ("VN_DGCNN", "vn_dense", dict(channels=[8, 16], emb_dim=32, k_neighbors=8)),
    ],
)
def test_cuda_amp_fp16_stays_finite_and_fp32_outputs(
    encoder_type: str,
    head_type: str,
    enc_kw: dict,
) -> None:
    device = torch.device("cuda")
    model = LightningSymmetryModel(
        encoder_type=encoder_type,
        head_type=head_type,
        amount_of_plane_normals_predicted=8,
        use_conf_logits=True,
        encoder_kwargs=enc_kw,
    ).to(device)
    pts = torch.randn(2, 64, 3, device=device)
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
