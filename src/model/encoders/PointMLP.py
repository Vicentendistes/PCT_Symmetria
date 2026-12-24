"""PointMLP encoder in pure PyTorch (Ma et al., ICLR 2022).

Implements the Geometric Affine Module (GAM) with isotropic scalar neighborhood
normalization + Pre-Extraction / Pos-Extraction Residual MLPs over pure-PyTorch kNN
and subsampling. Supports ``"elite"`` (~0.7M enc), ``"mid"`` (~4M enc, E14-matched),
and ``"std"`` (~12M enc) presets, with optional Feature Propagation for dense heads.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.encoders.PointNetPP import FeaturePropagation
from src.model.encoders.point_ops import (
    UmbrellaRepSurf,
    index_points,
    knn_indices,
    subsample_points,
)
from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput

# (embed_dim, pre_blocks, pos_blocks, reducers, k_default)
_POINTMLP_PRESETS: dict[str, tuple[int, tuple[int, ...], tuple[int, ...], int, int]] = {
    "elite": (32, (1, 1, 2, 1), (1, 1, 2, 1), 2, 16),
    "mid": (48, (1, 2, 2, 1), (1, 2, 2, 1), 2, 16),
    "std": (64, (2, 2, 2, 2), (2, 2, 2, 2), 1, 24),
}


class _ConvBNReLU1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ResMLP1d(nn.Module):
    def __init__(self, channels: int, reducer: int = 1) -> None:
        super().__init__()
        mid = max(16, channels // reducer)
        self.net = nn.Sequential(
            nn.Conv1d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class _GeometricAffineGrouper(nn.Module):
    """Subsample + kNN grouping + isotropic Geometric Affine normalization (Ma et al. 2022)."""

    def __init__(
        self,
        channels: int,
        npoint: int,
        k_neighbors: int,
        sampling_mode: str = "fps",
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.k_neighbors = k_neighbors
        self.sampling_mode = sampling_mode
        # Learnable affine parameters over [grouped_feat, grouped_xyz] or grouped_feat
        self.alpha = nn.Parameter(torch.ones(1, channels + 3, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels + 3, 1, 1))

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub_idx = subsample_points(xyz, self.npoint, mode=self.sampling_mode)  # (B, S)
        new_xyz = index_points(xyz, sub_idx)  # (B, 3, S)
        new_feat = index_points(feat, sub_idx)  # (B, C, S)

        grp_idx = knn_indices(xyz, k=self.k_neighbors, query_bcn=new_xyz)  # (B, S, K)
        grp_xyz = index_points(xyz, grp_idx)  # (B, 3, S, K)
        grp_feat = index_points(feat, grp_idx)  # (B, C, S, K)

        center = torch.cat([new_feat, new_xyz], dim=1).unsqueeze(-1)  # (B, C+3, S, 1)
        grouped = torch.cat([grp_feat, grp_xyz], dim=1)  # (B, C+3, S, K)

        # Isotropic scalar std in FP32 preserves local 3D angles under AMP
        with torch.amp.autocast(device_type=xyz.device.type, enabled=False):
            diff = grouped.float() - center.float()
            std = torch.sqrt(diff.pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-5)
            normed = diff / std

        normed = normed.to(dtype=feat.dtype) * self.alpha + self.beta
        # Concatenate normalized relative neighbor with center feature: (B, 2C+3, S, K)
        out = torch.cat([normed, new_feat.unsqueeze(-1).expand(-1, -1, -1, self.k_neighbors)], dim=1)
        return new_xyz, out


class _PointMLPStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        npoint: int,
        k_neighbors: int,
        pre_blocks: int,
        pos_blocks: int,
        reducer: int,
        sampling_mode: str = "fps",
    ) -> None:
        super().__init__()
        self.grouper = _GeometricAffineGrouper(
            channels=in_channels,
            npoint=npoint,
            k_neighbors=k_neighbors,
            sampling_mode=sampling_mode,
        )
        self.pre_proj = _ConvBNReLU1d(in_channels * 2 + 3, out_channels)
        self.pre_res = nn.Sequential(*[_ResMLP1d(out_channels, reducer=reducer) for _ in range(pre_blocks)])
        self.pos_res = nn.Sequential(*[_ResMLP1d(out_channels, reducer=reducer) for _ in range(pos_blocks)])

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_xyz, grouped = self.grouper(xyz, feat)  # (B, 2C_in+3, S, K)
        B, C_g, S, K = grouped.shape
        h = grouped.reshape(B, C_g, S * K)
        h = self.pre_res(self.pre_proj(h))
        h = h.reshape(B, -1, S, K).amax(dim=-1)  # (B, C_out, S)
        h = self.pos_res(h)
        return new_xyz, h


class PointMLPEncoder(nn.Module):
    """PointMLP (elite / mid / std) encoder returning unified ``EncoderOutput``."""

    def __init__(
        self,
        input_channels: int = 3,
        variant: str = "elite",
        k_neighbors: int | None = None,
        sampling_mode: str = "fps",
        use_fp: bool = True,
        point_dim: int = 256,
        use_repsurf: bool = False,
        repsurf_k: int = 8,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if variant not in _POINTMLP_PRESETS:
            raise ValueError(
                f"PointMLP variant must be one of {tuple(_POINTMLP_PRESETS)}, got {variant!r}"
            )
        embed_dim, pre_list, pos_list, reducer, k_def = _POINTMLP_PRESETS[variant]
        k_eff = k_def if k_neighbors is None else int(k_neighbors)
        self.variant = variant
        self.use_fp = use_fp
        self.pooling = validate_pooling(pooling)

        in_ch = input_channels
        if use_repsurf:
            self.repsurf = UmbrellaRepSurf(k_neighbors=repsurf_k, out_channels=10)
            in_ch += self.repsurf.out_channels
        else:
            self.repsurf = None

        self.stem = _ConvBNReLU1d(in_ch, embed_dim)

        widths = [embed_dim * 2, embed_dim * 4, embed_dim * 8, embed_dim * 16]
        npoints = [512, 256, 128, 64]
        stages: list[_PointMLPStage] = []
        prev_c = embed_dim
        for np_s, w_s, n_pre, n_pos in zip(npoints, widths, pre_list, pos_list):
            stages.append(
                _PointMLPStage(
                    in_channels=prev_c,
                    out_channels=w_s,
                    npoint=np_s,
                    k_neighbors=k_eff,
                    pre_blocks=n_pre,
                    pos_blocks=n_pos,
                    reducer=reducer,
                    sampling_mode=sampling_mode,
                )
            )
            prev_c = w_s
        self.stages = nn.ModuleList(stages)

        global_dim = widths[-1]
        if use_fp:
            self.fp4 = FeaturePropagation(widths[3] + widths[2], [256, 256])
            self.fp3 = FeaturePropagation(256 + widths[1], [256, 192])
            self.fp2 = FeaturePropagation(192 + widths[0], [192, 128])
            self.fp1 = FeaturePropagation(128 + embed_dim, [128, point_dim])
            self.point_dim = point_dim
        else:
            self.fp4 = self.fp3 = self.fp2 = self.fp1 = None
            self.point_dim = global_dim

        self.global_dim = global_dim
        self.output_dim = self.point_dim + self.global_dim
        self.sw_pooling = build_weighted_pooling(self.pooling, global_dim)

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        xyz0 = x[:, :3, :]
        h0 = torch.cat([x, self.repsurf(xyz0)], dim=1) if self.repsurf is not None else x
        f0 = self.stem(h0)

        xyz_list = [xyz0]
        feat_list = [f0]
        xyz_cur, feat_cur = xyz0, f0
        for stage in self.stages:
            xyz_cur, feat_cur = stage(xyz_cur, feat_cur)
            xyz_list.append(xyz_cur)
            feat_list.append(feat_cur)

        global_feature = global_pool(feat_list[-1], self.pooling, self.sw_pooling)

        if self.use_fp and self.fp4 is not None:
            up3 = self.fp4(xyz_list[3], xyz_list[4], feat_list[3], feat_list[4])
            up2 = self.fp3(xyz_list[2], xyz_list[3], feat_list[2], up3)
            up1 = self.fp2(xyz_list[1], xyz_list[2], feat_list[1], up2)
            point_features = self.fp1(xyz_list[0], xyz_list[1], feat_list[0], up1)
        else:
            point_features = feat_list[-1]  # (B, global_dim, 64) superpoints

        return EncoderOutput(
            point_features=point_features,
            global_feature=global_feature,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()
