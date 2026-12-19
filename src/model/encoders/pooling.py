"""Global pooling shared by all encoders: (B, C, N) point descriptors -> (B, C) global vector.

Each encoder owns its *native* default (PCT family: ``"weighted"``; PointNet: ``"max"``) and
accepts an ``pooling`` override for pooling ablations. The learnable weighted pooling is always
stored in the encoder attribute ``sw_pooling`` so thesis checkpoints keep their state_dict keys
(``encoder.sw_pooling.mlp.*``); ``"max"`` and ``"mean"`` are parameter-free.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_POOLINGS = ("weighted", "max", "mean")


class SpatiallyWeightedPooling(nn.Module):
    """
    Spatially Weighted Pooling Module.
    Aprende a darle una ponderación (score) a cada punto de la nube
    para crear un vector global más representativo que un simple Max Pooling.
    """

    def __init__(self, channels):
        super(SpatiallyWeightedPooling, self).__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, channels // 2, 1),
            nn.BatchNorm1d(channels // 2),
            nn.ReLU(),
            nn.Conv1d(channels // 2, 1, 1),
        )

    def forward(self, x):
        # x shape: (B, channels, N)
        scores = self.mlp(x)  # (B, 1, N)
        weights = F.softmax(scores, dim=2)  # (B, 1, N)
        global_feat = torch.sum(x * weights, dim=2)  # (B, channels)
        return global_feat, weights


def validate_pooling(pooling: str) -> str:
    """Return ``pooling`` if valid; raise instead of silently falling back to another mode."""
    if pooling not in VALID_POOLINGS:
        raise ValueError(f"pooling must be one of {VALID_POOLINGS}, got {pooling!r}")
    return pooling


def build_weighted_pooling(pooling: str, channels: int) -> Optional[SpatiallyWeightedPooling]:
    """Learnable module for ``"weighted"``; ``None`` for the parameter-free modes."""
    return SpatiallyWeightedPooling(channels) if pooling == "weighted" else None


def global_pool(
    features: torch.Tensor,
    pooling: str,
    sw_pooling: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Reduce ``features`` (B, C, N) to (B, C) with the selected pooling."""
    if pooling == "weighted":
        if sw_pooling is None:
            raise RuntimeError("weighted pooling requested but the encoder has no sw_pooling module")
        return sw_pooling(features)[0]
    if pooling == "max":
        return features.max(dim=2).values
    if pooling == "mean":
        return features.mean(dim=2)
    raise ValueError(f"pooling must be one of {VALID_POOLINGS}, got {pooling!r}")
