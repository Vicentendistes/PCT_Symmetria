"""Shared encoder output contract for dense, global, query, equivariant, and token heads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class EncoderOutput:
    """Unified feature bundle returned by point-cloud backbones.

    Keeping scalar (`point_features`, `global_feature`) and optional SO(3)-equivariant
    tensors (`equivariant_points`, `equivariant_global`) in one lightweight container lets
    dense, global, cross-attention query, future Vector Neurons, and autoregressive token
    heads plug into the same encoders without rewriting backbones.
    """

    point_features: Optional[torch.Tensor] = None       # (B, C_p, N)
    global_feature: Optional[torch.Tensor] = None       # (B, C_g)
    dense_features: Optional[torch.Tensor] = None       # (B, C_dense, N)
    trans_matrix: Optional[torch.Tensor] = None         # (B, 3, 3)
    equivariant_points: Optional[torch.Tensor] = None   # (B, C_v, 3, N)
    equivariant_global: Optional[torch.Tensor] = None   # (B, C_v, 3)

    def get_dense_features(self) -> torch.Tensor:
        if self.dense_features is not None:
            return self.dense_features
        if self.point_features is not None and self.global_feature is not None:
            n_points = self.point_features.size(2)
            global_exp = self.global_feature.unsqueeze(-1).expand(-1, -1, n_points)
            return torch.cat([self.point_features, global_exp], dim=1)
        if self.point_features is not None:
            return self.point_features
        raise ValueError("EncoderOutput has neither dense_features nor point_features.")

    def get_global_feature(self) -> torch.Tensor:
        if self.global_feature is not None:
            return self.global_feature
        if self.point_features is not None:
            return self.point_features.amax(dim=-1)
        raise ValueError("EncoderOutput has neither global_feature nor point_features.")
