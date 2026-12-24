"""PointNeXt encoder in pure PyTorch (Qian et al., NeurIPS 2022).

Implements the modern Set Abstraction + separable Inverted Residual MLP (``InvResMLP``)
with relative coordinate normalization (``Delta p / r``) and optional Feature Propagation
decoder (``use_fp=True`` for dense heads, ``False`` for global / query_attn heads).
Zero compiled CUDA C++ extensions (``pointnet2_batch`` / ``pointops`` not required).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.encoders.PointNetPP import FeaturePropagation
from src.model.encoders.point_ops import (
    UmbrellaRepSurf,
    ball_query,
    index_points,
    knn_indices,
    subsample_points,
)
from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput

# (c_init, block_depths_per_stage) following Qian et al. NeurIPS 2022
_POINTNEXT_PRESETS: dict[str, tuple[int, tuple[int, int, int, int]]] = {
    "S": (32, (0, 0, 0, 0)),
    "B": (32, (1, 2, 1, 1)),
    "L": (32, (2, 4, 2, 2)),
}


class _InvResMLP(nn.Module):
    """Separable Inverted Residual MLP block (Qian et al., NeurIPS 2022).

    Applies a lightweight local aggregation MLP over the K neighbors, max-pools to
    centroids, then applies a 4x inverted bottleneck pointwise MLP + residual skip.
    """

    def __init__(
        self,
        channels: int,
        radius: float,
        k_neighbors: int = 16,
        expansion: int = 4,
        use_knn: bool = False,
    ) -> None:
        super().__init__()
        self.radius = float(radius)
        self.k_neighbors = k_neighbors
        self.use_knn = use_knn

        # Separable local Conv2d over [rel_xyz / r, feat_j] -> max-pool
        self.local_conv = nn.Sequential(
            nn.Conv2d(channels + 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        # Inverted bottleneck on centroids only (keeps VRAM low!)
        mid_ch = channels * expansion
        self.pw_mlp = nn.Sequential(
            nn.Conv1d(channels, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_ch, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        if self.use_knn:
            idx = knn_indices(xyz, k=self.k_neighbors)
        else:
            idx = ball_query(xyz, xyz, radius=self.radius, nsample=self.k_neighbors)
        rel_xyz = (index_points(xyz, idx) - xyz.unsqueeze(-1)) / self.radius
        nbr_feat = index_points(feat, idx)
        agg = self.local_conv(torch.cat([rel_xyz, nbr_feat], dim=1)).amax(dim=-1)
        out = feat + self.pw_mlp(agg)
        return self.act(out)


class _PointNeXtStage(nn.Module):
    """Downsampling Set Abstraction followed by ``num_blocks`` InvResMLP blocks."""

    def __init__(
        self,
        npoint: int,
        radius: float,
        k_neighbors: int,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        sampling_mode: str = "fps",
        use_knn: bool = False,
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.radius = float(radius)
        self.k_neighbors = k_neighbors
        self.sampling_mode = sampling_mode
        self.use_knn = use_knn

        self.sa_conv = nn.Sequential(
            nn.Conv2d(in_channels + 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.skip_conv = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.blocks = nn.ModuleList(
            [
                _InvResMLP(
                    channels=out_channels,
                    radius=radius,
                    k_neighbors=k_neighbors,
                    expansion=4,
                    use_knn=use_knn,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub_idx = subsample_points(xyz, self.npoint, mode=self.sampling_mode)
        new_xyz = index_points(xyz, sub_idx)
        center_feat = index_points(feat, sub_idx)

        if self.use_knn:
            grp_idx = knn_indices(xyz, k=self.k_neighbors, query_bcn=new_xyz)
        else:
            grp_idx = ball_query(xyz, new_xyz, radius=self.radius, nsample=self.k_neighbors)

        rel_xyz = (index_points(xyz, grp_idx) - new_xyz.unsqueeze(-1)) / self.radius
        nbr_feat = index_points(feat, grp_idx)
        out = self.sa_conv(torch.cat([rel_xyz, nbr_feat], dim=1)).amax(dim=-1)
        out = out + self.skip_conv(center_feat)

        for blk in self.blocks:
            out = blk(new_xyz, out)
        return new_xyz, out


class PointNeXtEncoder(nn.Module):
    """PointNeXt (S / B / L) encoder returning unified ``EncoderOutput``."""

    def __init__(
        self,
        input_channels: int = 3,
        variant: str = "B",
        c_init: int | None = None,
        k_neighbors: int = 16,
        sampling_mode: str = "fps",
        use_knn: bool = False,
        use_fp: bool = True,
        point_dim: int = 256,
        use_repsurf: bool = False,
        repsurf_k: int = 8,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if variant not in _POINTNEXT_PRESETS:
            raise ValueError(
                f"PointNeXt variant must be one of {tuple(_POINTNEXT_PRESETS)}, got {variant!r}"
            )
        default_c, depths = _POINTNEXT_PRESETS[variant]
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

        # 4 hierarchical stages tuned for unit-sphere N=1024 clouds: 512 -> 256 -> 128 -> 32
        widths = [c0 * 2, c0 * 4, c0 * 8, c0 * 16]
        npoints = [512, 256, 128, 32]
        radii = [0.15, 0.30, 0.55, 0.90]

        stages: list[_PointNeXtStage] = []
        prev_c = c0
        for np_s, r_s, w_s, d_s in zip(npoints, radii, widths, depths):
            stages.append(
                _PointNeXtStage(
                    npoint=np_s,
                    radius=r_s,
                    k_neighbors=k_neighbors,
                    in_channels=prev_c,
                    out_channels=w_s,
                    num_blocks=d_s,
                    sampling_mode=sampling_mode,
                    use_knn=use_knn,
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
