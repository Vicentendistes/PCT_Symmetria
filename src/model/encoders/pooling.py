"""Reusable global pooling layers (max, mean, spatially weighted)."""

from __future__ import annotations

import torch
from torch import nn


class GlobalPooling(nn.Module):
    """Reduce point descriptors ``(B, C, N)`` to a global vector ``(B, C)``."""

    def __init__(self, channels: int, mode: str = "max") -> None:
        super().__init__()
        if mode not in {"max", "mean", "weighted"}:
            raise ValueError(f"pooling mode must be 'max', 'mean', or 'weighted', got {mode!r}")
        self.mode = mode
        if mode == "weighted":
            hidden = max(1, channels // 2)
            self.weights = nn.Sequential(
                nn.Conv1d(channels, hidden, 1),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Conv1d(hidden, 1, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "max":
            return x.amax(dim=-1)
        if self.mode == "mean":
            return x.mean(dim=-1)
        return (x * torch.softmax(self.weights(x), dim=-1)).sum(dim=-1)
