"""PointNet++ (SSG & MSG) encoder in pure PyTorch (Qi et al., NeurIPS 2017).

Supports encoder-only Set Abstraction (``use_fp=False`` for fast global / query_attn
heads) and full Set Abstraction + Feature Propagation (``use_fp=True`` for dense
per-point voting). Uses pure-PyTorch ``ball_query``, ``three_nn_interpolate``, and
configurable ``sampling_mode`` (``"fps"`` | ``"prefix"`` | ``"random"``).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.model.encoders.point_ops import (
    UmbrellaRepSurf,
    ball_query,
    index_points,
    subsample_points,
    three_nn_interpolate,
)
from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput


class SetAbstractionMSG(nn.Module):
    """Single-Scale (len(radii)==1) or Multi-Scale (len(radii)>1) Set Abstraction."""

    def __init__(
        self,
        npoint: int,
        radii: Sequence[float],
        nsamples: Sequence[int],
        in_channels: int,
        mlp_list: Sequence[Sequence[int]],
        sampling_mode: str = "fps",
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.radii = list(radii)
        self.nsamples = list(nsamples)
        self.sampling_mode = sampling_mode
        self.branches = nn.ModuleList()

        out_ch = 0
        for mlp in mlp_list:
            layers: list[nn.Module] = []
            last_c = in_channels + 3
            for c in mlp:
                layers.extend(
                    [
                        nn.Conv2d(last_c, c, kernel_size=1, bias=False),
                        nn.BatchNorm2d(c),
                        nn.ReLU(inplace=True),
                    ]
                )
                last_c = c
            self.branches.append(nn.Sequential(*layers))
            out_ch += last_c
        self.out_channels = out_ch

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = subsample_points(xyz, self.npoint, mode=self.sampling_mode)  # (B, S)
        new_xyz = index_points(xyz, idx)  # (B, 3, S)

        outs: list[torch.Tensor] = []
        for radius, nsample, branch in zip(self.radii, self.nsamples, self.branches):
            group_idx = ball_query(xyz, new_xyz, radius=radius, nsample=nsample)  # (B, S, K)
            grouped_xyz = index_points(xyz, group_idx) - new_xyz.unsqueeze(-1)  # (B, 3, S, K)
            if feat is not None:
                grouped_feat = index_points(feat, group_idx)
                grouped = torch.cat([grouped_xyz, grouped_feat], dim=1)
            else:
                grouped = grouped_xyz
            outs.append(branch(grouped).amax(dim=-1))  # (B, C_b, S)

        return new_xyz, torch.cat(outs, dim=1)


class FeaturePropagation(nn.Module):
    """PointNet++ Feature Propagation: 3-NN IDW interpolation + skip concat + MLP."""

    def __init__(self, in_channels: int, mlp: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_c = in_channels
        for c in mlp:
            layers.extend(
                [
                    nn.Conv1d(last_c, c, kernel_size=1, bias=False),
                    nn.BatchNorm1d(c),
                    nn.ReLU(inplace=True),
                ]
            )
            last_c = c
        self.mlp = nn.Sequential(*layers)
        self.out_channels = last_c

    def forward(
        self,
        xyz_fine: torch.Tensor,
        xyz_coarse: torch.Tensor,
        feat_fine: torch.Tensor | None,
        feat_coarse: torch.Tensor,
    ) -> torch.Tensor:
        interp = three_nn_interpolate(xyz_fine, xyz_coarse, feat_coarse)
        cat = torch.cat([feat_fine, interp], dim=1) if feat_fine is not None else interp
        return self.mlp(cat)


class PointNetPPEncoder(nn.Module):
    """PointNet++ SSG/MSG backbone compatible with dense, global, and query_attn heads."""

    def __init__(
        self,
        input_channels: int = 3,
        variant: str = "ssg",
        sampling_mode: str = "fps",
        use_fp: bool = True,
        global_dim: int = 512,
        point_dim: int = 256,
        use_repsurf: bool = False,
        repsurf_k: int = 8,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if variant not in ("ssg", "msg"):
            raise ValueError(f"PointNetPP variant must be 'ssg' or 'msg', got {variant!r}")
        self.variant = variant
        self.use_fp = use_fp
        self.pooling = validate_pooling(pooling)

        extra_in = input_channels - 3
        if use_repsurf:
            self.repsurf = UmbrellaRepSurf(k_neighbors=repsurf_k, out_channels=10)
            extra_in += self.repsurf.out_channels
        else:
            self.repsurf = None

        if variant == "ssg":
            self.sa1 = SetAbstractionMSG(
                npoint=512, radii=[0.2], nsamples=[32],
                in_channels=extra_in, mlp_list=[[64, 64, 128]], sampling_mode=sampling_mode,
            )
            self.sa2 = SetAbstractionMSG(
                npoint=128, radii=[0.4], nsamples=[32],
                in_channels=self.sa1.out_channels, mlp_list=[[128, 128, 256]], sampling_mode=sampling_mode,
            )
            self.sa3 = SetAbstractionMSG(
                npoint=32, radii=[0.8], nsamples=[32],
                in_channels=self.sa2.out_channels, mlp_list=[[256, 256, global_dim]], sampling_mode=sampling_mode,
            )
        else:  # msg
            self.sa1 = SetAbstractionMSG(
                npoint=512, radii=[0.1, 0.2, 0.4], nsamples=[16, 32, 64],
                in_channels=extra_in, mlp_list=[[32, 32, 64], [64, 64, 128], [64, 96, 128]],
                sampling_mode=sampling_mode,
            )
            self.sa2 = SetAbstractionMSG(
                npoint=128, radii=[0.2, 0.4, 0.8], nsamples=[32, 64, 64],
                in_channels=self.sa1.out_channels, mlp_list=[[64, 64, 128], [128, 128, 256], [128, 128, 256]],
                sampling_mode=sampling_mode,
            )
            self.sa3 = SetAbstractionMSG(
                npoint=32, radii=[0.6, 1.0], nsamples=[32, 32],
                in_channels=self.sa2.out_channels, mlp_list=[[128, 196, 256], [128, 196, 256]],
                sampling_mode=sampling_mode,
            )
            if self.sa3.out_channels != global_dim:
                self.sa3_proj = nn.Sequential(
                    nn.Conv1d(self.sa3.out_channels, global_dim, 1, bias=False),
                    nn.BatchNorm1d(global_dim),
                    nn.ReLU(inplace=True),
                )
            else:
                self.sa3_proj = None

        if not hasattr(self, "sa3_proj"):
            self.sa3_proj = None

        c1 = self.sa1.out_channels
        c2 = self.sa2.out_channels
        c3 = global_dim

        if use_fp:
            self.fp3 = FeaturePropagation(c3 + c2, [256, 256])
            self.fp2 = FeaturePropagation(256 + c1, [256, 128])
            self.fp1 = FeaturePropagation(128 + extra_in, [128, point_dim])
            self.point_dim = point_dim
        else:
            # For global/query_attn heads, point_features exposes the superpoints of SA3 (S=32)
            self.fp3 = self.fp2 = self.fp1 = None
            self.point_dim = c3

        self.global_dim = global_dim
        self.output_dim = self.point_dim + self.global_dim
        self.sw_pooling = build_weighted_pooling(self.pooling, global_dim)

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        xyz0 = x[:, :3, :]
        feat0 = x[:, 3:, :] if x.shape[1] > 3 else None
        if self.repsurf is not None:
            surf = self.repsurf(xyz0)
            feat0 = surf if feat0 is None else torch.cat([feat0, surf], dim=1)

        xyz1, f1 = self.sa1(xyz0, feat0)
        xyz2, f2 = self.sa2(xyz1, f1)
        xyz3, f3 = self.sa3(xyz2, f2)
        if self.sa3_proj is not None:
            f3 = self.sa3_proj(f3)

        global_feature = global_pool(f3, self.pooling, self.sw_pooling)

        if self.use_fp and self.fp3 is not None and self.fp2 is not None and self.fp1 is not None:
            up2 = self.fp3(xyz2, xyz3, f2, f3)
            up1 = self.fp2(xyz1, xyz2, f1, up2)
            point_features = self.fp1(xyz0, xyz1, feat0, up1)
        else:
            point_features = f3  # (B, global_dim, 32) superpoints for query_attn

        return EncoderOutput(
            point_features=point_features,
            global_feature=global_feature,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()
