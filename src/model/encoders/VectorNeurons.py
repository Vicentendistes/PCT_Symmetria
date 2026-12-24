"""Vector Neurons O(3)/SO(3)-equivariant encoders in pure PyTorch (Deng et al., ICCV 2021).

Implements ``VNPointNetEncoder`` and ``VNDGCNNEncoder`` inspired by ``FlyingGiraffe/vnn``.
Every layer operates on 3D vector channels ``(B, C_v, 3, N)`` so rotating the input
point cloud by any ``R in O(3)`` rotates every latent vector by exact ``R``.

Mathematical note for reflection symmetry detection:
  Because standard VN layers are O(3)-equivariant, any global vector ``g`` of a
  reflection-symmetric shape is forced to satisfy ``g . n = 0`` (lying inside the
  symmetry plane). Per-point features ``equivariant_points`` avoid this obstruction
  because mirror points (i, j) freely predict +n and -n (the same plane under
  sign-invariant SymPointLoss and cosine DBSCAN). Therefore VN encoders should be
  paired with ``head_type="vn_dense"`` (``VNDensePlaneHead``).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.model.encoders.point_ops import knn_indices
from src.model.encoders.types import EncoderOutput


class VNLinear(nn.Module):
    """Bias-free linear mixing across vector channels: ``(B, C_in, 3, ...) -> (B, C_out, 3, ...)``."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Move channel dim to last, apply bias-free Linear, move back
        return self.map_to_feat(x.transpose(1, -1)).transpose(1, -1).contiguous()


class VNBatchNorm(nn.Module):
    """Equivariant batch normalization acting purely on vector L2 norms (in FP32)."""

    def __init__(self, num_features: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 3, N) or (B, C, 3, N, K)
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            norm = torch.linalg.norm(xf, dim=2).clamp_min(self.eps)  # (B, C, ...)
            orig_shape = norm.shape
            norm_flat = norm.reshape(orig_shape[0], orig_shape[1], -1)
            norm_bn = self.bn(norm_flat).reshape(orig_shape)
            scale = norm_bn / norm
            out = xf * scale.unsqueeze(2)
        return out.to(dtype=orig_dtype)


class VNLeakyReLU(nn.Module):
    """Equivariant vector LeakyReLU via learned directional projection (Deng et al. 2021)."""

    def __init__(
        self,
        in_channels: int,
        share_nonlinearity: bool = False,
        negative_slope: float = 0.2,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.negative_slope = negative_slope
        self.eps = eps
        k_ch = 1 if share_nonlinearity else in_channels
        self.map_to_dir = VNLinear(in_channels, k_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        d = self.map_to_dir(x)  # (B, C or 1, 3, ...)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            df = d.float()
            dotprod = (xf * df).sum(dim=2, keepdim=True)  # (B, C, 1, ...)
            mask = (dotprod >= 0.0).float()
            d_norm_sq = (df * df).sum(dim=2, keepdim=True).clamp_min(self.eps)
            proj = xf - (dotprod / d_norm_sq) * df
            out = self.negative_slope * xf + (1.0 - self.negative_slope) * (
                mask * xf + (1.0 - mask) * proj
            )
        return out.to(dtype=orig_dtype)


class VNLinearLeakyReLU(nn.Module):
    """Standard VNLinear -> optional VNBatchNorm -> VNLeakyReLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_bn: bool = True,
        share_nonlinearity: bool = False,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.linear = VNLinear(in_channels, out_channels)
        self.bn = VNBatchNorm(out_channels) if use_bn else nn.Identity()
        self.act = VNLeakyReLU(
            out_channels,
            share_nonlinearity=share_nonlinearity,
            negative_slope=negative_slope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.linear(x)))


class VNMaxPool(nn.Module):
    """Equivariant max-pooling along the last dimension using learned projection directions."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.map_to_dir = VNLinear(in_channels, in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 3, ..., M) -> pools over last dim M
        d = self.map_to_dir(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            score = (x.float() * d.float()).sum(dim=2)  # (B, C, ..., M)
            idx = score.argmax(dim=-1, keepdim=True)  # (B, C, ..., 1)
        idx_exp = idx.unsqueeze(2).expand(*x.shape[:2], 3, *idx.shape[2:])
        return torch.gather(x, dim=-1, index=idx_exp).squeeze(-1)


class VNStdFeature(nn.Module):
    """Extracts O(3)-invariant scalar features via inner products with learned equivariant frame."""

    def __init__(self, in_channels: int, num_frame_vecs: int = 3) -> None:
        super().__init__()
        self.num_frame_vecs = num_frame_vecs
        self.frame_net = nn.Sequential(
            VNLinearLeakyReLU(in_channels, in_channels // 2 if in_channels >= 4 else in_channels),
            VNLinear(in_channels // 2 if in_channels >= 4 else in_channels, num_frame_vecs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, C, 3, N)`` equivariant features -> ``(B, C * num_frame_vecs, N)`` O(3)-invariant scalars."""
        z0 = self.frame_net(x)  # (B, F, 3, N)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            zf = z0.float()
            # Normalize frame vectors to keep invariant dot-products bounded
            zf = zf / torch.linalg.norm(zf, dim=2, keepdim=True).clamp_min(1e-6)
            # Inner products: (B, C, F, N) = sum_d xf(B, C, d, N) * zf(B, F, d, N)
            inv = torch.einsum("bcdn,bfdn->bcfn", xf, zf)
            B, C, F_dim, N = inv.shape
            return inv.reshape(B, C * F_dim, N)


def _vn_knn_indices(x_bc3n: torch.Tensor, k: int) -> torch.Tensor:
    """O(3)-invariant kNN over vector features using Frobenius norm ||V_i - V_j||_F."""
    B, C, _, N = x_bc3n.shape
    flat = x_bc3n.reshape(B, C * 3, N)
    return knn_indices(flat, k=k)


def _vn_gather_neighbors(x_bc3n: torch.Tensor, idx_bnk: torch.Tensor) -> torch.Tensor:
    """Gather ``(B, C, 3, N)`` at ``(B, N, K)`` -> ``(B, C, 3, N, K)``."""
    B, C, _, N = x_bc3n.shape
    K = idx_bnk.shape[2]
    flat = x_bc3n.reshape(B, C * 3, N)
    idx_flat = idx_bnk.reshape(B, 1, N * K).expand(B, C * 3, N * K)
    out = torch.gather(flat, 2, idx_flat)
    return out.reshape(B, C, 3, N, K)


class _VNEdgeConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, k_neighbors: int = 16) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.conv = VNLinearLeakyReLU(in_channels * 2, out_channels)
        self.pool = VNMaxPool(out_channels)

    def forward(self, x: torch.Tensor, static_idx: torch.Tensor | None = None) -> torch.Tensor:
        idx = _vn_knn_indices(x, self.k_neighbors) if static_idx is None else static_idx
        nbrs = _vn_gather_neighbors(x, idx)  # (B, C, 3, N, K)
        center = x.unsqueeze(-1).expand_as(nbrs)
        edge = torch.cat([nbrs - center, center], dim=1)  # (B, 2C, 3, N, K)
        return self.pool(self.conv(edge))  # (B, C_out, 3, N)


class VNPointNetEncoder(nn.Module):
    """O(3)-equivariant PointNet backbone (Deng et al., ICCV 2021) for dense VN heads."""

    def __init__(
        self,
        input_channels: int = 3,
        hidden_dim: int = 128,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if input_channels != 3:
            raise ValueError("VNPointNetEncoder requires input_channels == 3 (XYZ coordinates).")
        if pooling not in ("max", "mean"):
            raise ValueError(f"VNPointNetEncoder pooling must be 'max' or 'mean', got {pooling!r}")
        self.pooling = pooling
        c1 = max(16, hidden_dim // 4)
        c2 = max(32, hidden_dim // 2)
        c3 = hidden_dim

        # Input x: (B, 1, 3, N); enrich with [x, x - mean(x)] -> 2 vector channels
        self.local_mlp = VNLinearLeakyReLU(2, c1)
        self.deep_mlp = nn.Sequential(
            VNLinearLeakyReLU(c1, c2),
            VNLinearLeakyReLU(c2, c3),
        )
        self.vn_pool = VNMaxPool(c3) if pooling == "max" else None
        self.std_feature = VNStdFeature(c1 + c3, num_frame_vecs=3)

        self.equiv_point_dim = c1 + c3
        self.equiv_global_dim = c3
        self.point_dim = (c1 + c3) * 3
        self.global_dim = (c1 + c3) * 3
        self.output_dim = self.point_dim

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        # x: (B, 3, N) -> (B, 1, 3, N)
        v = x.unsqueeze(1)
        v_centered = v - v.mean(dim=-1, keepdim=True)
        v_in = torch.cat([v, v_centered], dim=1)  # (B, 2, 3, N)

        v_local = self.local_mlp(v_in)  # (B, c1, 3, N)
        v_deep = self.deep_mlp(v_local)  # (B, c3, 3, N)
        v_global = (
            self.vn_pool(v_deep)
            if self.vn_pool is not None
            else v_deep.mean(dim=-1)
        )  # (B, c3, 3)

        v_cat = torch.cat(
            [v_local, v_global.unsqueeze(-1).expand(-1, -1, -1, x.shape[2])],
            dim=1,
        )  # (B, c1+c3, 3, N)
        inv_points = self.std_feature(v_cat)  # (B, (c1+c3)*3, N)
        inv_global = inv_points.amax(dim=-1)

        return EncoderOutput(
            point_features=inv_points,
            global_feature=inv_global,
            equivariant_points=v_cat,
            equivariant_global=v_global,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()


class VNDGCNNEncoder(nn.Module):
    """O(3)-equivariant DGCNN backbone (Deng et al., ICCV 2021) for dense VN heads."""

    def __init__(
        self,
        input_channels: int = 3,
        channels: Sequence[int] = (24, 24, 48, 96),
        emb_dim: int = 128,
        k_neighbors: int = 16,
        dynamic_graph: bool = True,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if input_channels != 3:
            raise ValueError("VNDGCNNEncoder requires input_channels == 3 (XYZ coordinates).")
        if pooling not in ("max", "mean"):
            raise ValueError(f"VNDGCNNEncoder pooling must be 'max' or 'mean', got {pooling!r}")
        self.pooling = pooling
        self.k_neighbors = k_neighbors
        self.dynamic_graph = dynamic_graph

        layers: list[_VNEdgeConv] = []
        prev_c = 1
        for ch in channels:
            layers.append(_VNEdgeConv(prev_c, int(ch), k_neighbors=k_neighbors))
            prev_c = int(ch)
        self.edge_convs = nn.ModuleList(layers)

        concat_c = sum(int(c) for c in channels)
        self.emb_conv = VNLinearLeakyReLU(concat_c, emb_dim)
        self.vn_pool = VNMaxPool(emb_dim) if pooling == "max" else None
        self.point_proj = VNLinearLeakyReLU(concat_c, emb_dim)
        self.std_feature = VNStdFeature(emb_dim * 2, num_frame_vecs=3)

        self.equiv_point_dim = emb_dim * 2
        self.equiv_global_dim = emb_dim
        self.point_dim = (emb_dim * 2) * 3
        self.global_dim = (emb_dim * 2) * 3
        self.output_dim = self.point_dim

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        v = x.unsqueeze(1)  # (B, 1, 3, N)
        static_idx = None if self.dynamic_graph else _vn_knn_indices(v, self.k_neighbors)

        outs: list[torch.Tensor] = []
        h = v
        for layer in self.edge_convs:
            h = layer(h, static_idx=static_idx)
            outs.append(h)

        multi = torch.cat(outs, dim=1)  # (B, sum(channels), 3, N)
        v_emb = self.emb_conv(multi)
        v_global = (
            self.vn_pool(v_emb)
            if self.vn_pool is not None
            else v_emb.mean(dim=-1)
        )  # (B, emb_dim, 3)
        v_pts = self.point_proj(multi)  # (B, emb_dim, 3, N)
        v_cat = torch.cat(
            [v_pts, v_global.unsqueeze(-1).expand(-1, -1, -1, x.shape[2])],
            dim=1,
        )  # (B, 2*emb_dim, 3, N)

        inv_points = self.std_feature(v_cat)
        inv_global = inv_points.amax(dim=-1)
        return EncoderOutput(
            point_features=inv_points,
            global_feature=inv_global,
            equivariant_points=v_cat,
            equivariant_global=v_global,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()
