"""PointMetaBase encoder in pure PyTorch (Lin et al., CVPR 2023).

Key efficiency principle from "Meta Architecture for Point Cloud Analysis":
transform point features with 1D MLPs *before* neighborhood grouping, then add
a lightweight Explicit Position Embedding (EPE) of relative coordinates and
max-pool—avoiding expensive 4D Conv2d layers over ``(B, C, S, K)`` tensors.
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

# (c_init, block_depths_per_stage)
_POINTMETABASE_PRESETS: dict[str, tuple[int, tuple[int, int, int, int]]] = {
    "S": (32, (1, 1, 1, 1)),
    "B": (48, (1, 2, 2, 1)),
}


class _PointMetaBlock(nn.Module):
    """Pre-grouping MLP + Explicit Position Embedding (EPE) + max-pool + inverted FFN."""

    def __init__(self, channels: int, k_neighbors: int = 16, expansion: int = 4) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        # Feature transformation BEFORE grouping (O(S) instead of O(S*K))
        self.pre_mlp = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        # Lightweight Explicit Position Embedding on Delta p_ij (3 -> channels)
        self.epe = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        mid = channels * expansion
        self.ffn = nn.Sequential(
            nn.Conv1d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
        knn_idx: torch.Tensor,
    ) -> torch.Tensor:
        rel_xyz = index_points(xyz, knn_idx) - xyz.unsqueeze(-1)  # (B, 3, S, K)
        h = self.pre_mlp(feat)
        grouped = index_points(h, knn_idx) + self.epe(rel_xyz)  # (B, C, S, K)
        agg = grouped.amax(dim=-1)  # (B, C, S)
        return self.act(feat + self.ffn(agg))


class _PointMetaStage(nn.Module):
    """Downsampling via pre-grouping projection + EPE + max-pool, then ``num_blocks`` meta blocks."""

    def __init__(
        self,
        npoint: int,
        k_neighbors: int,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        sampling_mode: str = "fps",
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.k_neighbors = k_neighbors
        self.sampling_mode = sampling_mode

        self.down_proj = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.down_epe = nn.Sequential(
            nn.Conv2d(3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.blocks = nn.ModuleList(
            [_PointMetaBlock(out_channels, k_neighbors=k_neighbors) for _ in range(num_blocks)]
        )

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub_idx = subsample_points(xyz, self.npoint, mode=self.sampling_mode)
        new_xyz = index_points(xyz, sub_idx)

        grp_idx = knn_indices(xyz, k=self.k_neighbors, query_bcn=new_xyz)
        rel_xyz = index_points(xyz, grp_idx) - new_xyz.unsqueeze(-1)
        h = self.down_proj(feat)
        out = (index_points(h, grp_idx) + self.down_epe(rel_xyz)).amax(dim=-1)

        if len(self.blocks) > 0:
            # Reuse the same spatial kNN graph across all blocks within this resolution stage
            stage_knn = knn_indices(new_xyz, k=self.k_neighbors)
            for blk in self.blocks:
                out = blk(new_xyz, out, stage_knn)
        return new_xyz, out


class PointMetaBaseEncoder(nn.Module):
    """PointMetaBase (S / B) encoder returning unified ``EncoderOutput``."""

    def __init__(
        self,
        input_channels: int = 3,
        variant: str = "B",
        c_init: int | None = None,
        k_neighbors: int = 16,
        sampling_mode: str = "fps",
        use_fp: bool = True,
        point_dim: int = 256,
        use_repsurf: bool = False,
        repsurf_k: int = 8,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if variant not in _POINTMETABASE_PRESETS:
            raise ValueError(
                f"PointMetaBase variant must be one of {tuple(_POINTMETABASE_PRESETS)}, got {variant!r}"
            )
        default_c, depths = _POINTMETABASE_PRESETS[variant]
        c0 = default_c if c_init is None else int(c_init)
        self.variant = variant
        self.use_fp = use_fp
        self.pooling = validate_pooling(pooling)

        in_ch = input_channels
        if use_repsurf:
            self.repsurf = UmbrellaRepSurf(k_neighbors=repsurf_k, out_channels=10)
            in_ch += self.repsurf.out_channels
        else:
            self.repsurf = None

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, c0, kernel_size=1, bias=False),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
        )

        widths = [c0 * 2, c0 * 4, c0 * 8, c0 * 12]
        npoints = [512, 256, 128, 32]
        stages: list[_PointMetaStage] = []
        prev_c = c0
        for np_s, w_s, d_s in zip(npoints, widths, depths):
            stages.append(
                _PointMetaStage(
                    npoint=np_s,
                    k_neighbors=k_neighbors,
                    in_channels=prev_c,
                    out_channels=w_s,
                    num_blocks=d_s,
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
            self.fp1 = FeaturePropagation(128 + c0, [128, point_dim])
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
            point_features = feat_list[-1]  # (B, global_dim, 32) superpoints

        return EncoderOutput(
            point_features=point_features,
            global_feature=global_feature,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()
