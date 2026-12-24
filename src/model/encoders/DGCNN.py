"""Dynamic Graph CNN (DGCNN / EdgeConv) encoder in pure PyTorch (Wang et al., ACM TOG 2019).

Preserves full resolution (N=1024) across all EdgeConv layers without subsampling.
Setting ``dynamic_graph=True`` recomputes k-NN in latent feature space at each layer,
enabling distant mirror-symmetric points with congruent local geometry to connect directly;
setting ``dynamic_graph=False`` keeps static XYZ k-NN for surgical ablations.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from src.model.encoders.point_ops import UmbrellaRepSurf, index_points, knn_indices
from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput


class EdgeConvBlock(nn.Module):
    """Single EdgeConv layer: MLP([f_i, f_j - f_i]) followed by max-pooling over k neighbors."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k_neighbors: int = 20,
        use_residual: bool = False,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.use_residual = use_residual and (in_channels == out_channels)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

    def forward(self, x: torch.Tensor, static_idx: torch.Tensor | None = None) -> torch.Tensor:
        idx = (
            knn_indices(x, k=self.k_neighbors)
            if static_idx is None
            else static_idx
        )  # (B, N, K)
        nbrs = index_points(x, idx)  # (B, C, N, K)
        center = x.unsqueeze(-1).expand_as(nbrs)
        edge_feat = torch.cat([nbrs - center, center], dim=1)  # (B, 2C, N, K)
        out = self.conv(edge_feat).amax(dim=-1)  # (B, C_out, N)
        if self.use_residual:
            out = out + x
        return out


class DGCNNEncoder(nn.Module):
    """Modular DGCNN backbone returning multi-stage point descriptors and global vector.

    Presets:
      - Base (Wang et al. 2019): ``channels=(64, 64, 128, 256), emb_dim=512`` (~1.5M enc)
      - Wide (E14-matched):      ``channels=(128, 128, 256, 512), emb_dim=512`` (~4.3M enc)
    """

    def __init__(
        self,
        input_channels: int = 3,
        channels: Sequence[int] = (64, 64, 128, 256),
        emb_dim: int = 512,
        point_dim: int = 256,
        k_neighbors: int = 16,
        dynamic_graph: bool = True,
        use_residual: bool = True,
        use_repsurf: bool = False,
        repsurf_k: int = 8,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if len(channels) < 1:
            raise ValueError("DGCNN channels must contain at least one layer width.")
        self.pooling = validate_pooling(pooling)
        self.k_neighbors = k_neighbors
        self.dynamic_graph = dynamic_graph
        self.use_repsurf = use_repsurf

        in_ch = input_channels
        if use_repsurf:
            if input_channels < 3:
                raise ValueError("RepSurf requires at least 3 XYZ input channels.")
            self.repsurf = UmbrellaRepSurf(k_neighbors=repsurf_k, out_channels=10)
            in_ch += self.repsurf.out_channels
        else:
            self.repsurf = None

        layers: list[EdgeConvBlock] = []
        prev_ch = in_ch
        for ch in channels:
            layers.append(
                EdgeConvBlock(
                    in_channels=prev_ch,
                    out_channels=int(ch),
                    k_neighbors=k_neighbors,
                    use_residual=use_residual,
                )
            )
            prev_ch = int(ch)
        self.edge_convs = nn.ModuleList(layers)

        concat_ch = sum(int(c) for c in channels)
        self.emb_conv = nn.Sequential(
            nn.Conv1d(concat_ch, emb_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.point_proj = nn.Sequential(
            nn.Conv1d(concat_ch, point_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(point_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

        self.point_dim = point_dim
        self.global_dim = emb_dim
        self.output_dim = point_dim + emb_dim
        self.sw_pooling = build_weighted_pooling(self.pooling, emb_dim)

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        xyz = x[:, :3, :]
        static_idx = None if self.dynamic_graph else knn_indices(xyz, k=self.k_neighbors)

        h = torch.cat([x, self.repsurf(xyz)], dim=1) if self.repsurf is not None else x
        stage_outs: list[torch.Tensor] = []
        for idx_layer, layer in enumerate(self.edge_convs):
            # Layer 0 always groups in spatial coordinates (when input is XYZ / XYZ+surf)
            layer_idx = static_idx if (not self.dynamic_graph) else (
                knn_indices(xyz, k=self.k_neighbors) if (idx_layer == 0 and self.repsurf is not None) else None
            )
            h = layer(h, static_idx=layer_idx)
            stage_outs.append(h)

        multi_scale = torch.cat(stage_outs, dim=1)  # (B, sum(channels), N)
        emb = self.emb_conv(multi_scale)  # (B, emb_dim, N)
        point_features = self.point_proj(multi_scale)  # (B, point_dim, N)
        global_feature = global_pool(emb, self.pooling, self.sw_pooling)

        return EncoderOutput(
            point_features=point_features,
            global_feature=global_feature,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()
