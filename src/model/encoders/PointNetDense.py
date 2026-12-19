from __future__ import annotations

import torch
import torch.nn as nn

from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput


class InputTNet(nn.Module):
    def __init__(self, k: int = 3):
        super().__init__()
        self.k = k

        self.point_mlp = nn.Sequential(
            nn.Conv1d(k, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 1024, 1),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
        )

        self.global_mlp = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        self.matrix_head = nn.Linear(256, k * k)

        # Initialize delta to zero so A starts as the exact identity.
        nn.init.zeros_(self.matrix_head.weight)
        nn.init.zeros_(self.matrix_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]

        features = self.point_mlp(x)  # (B, 1024, N)
        global_feature = features.max(dim=2).values
        global_feature = self.global_mlp(global_feature)

        delta = self.matrix_head(global_feature)
        delta = delta.reshape(batch_size, self.k, self.k)

        identity = torch.eye(
            self.k,
            dtype=x.dtype,
            device=x.device,
        ).unsqueeze(0)

        return identity + delta  # (B, 3, 3)


class DensePointNetEncoder(nn.Module):
    """Unified PointNet backbone supporting both dense ([local; global]) and global heads.

    Default widths (64 -> 128 -> 1024) match the thesis PointNetDense checkpoint keys
    1-to-1 (`local_mlp`, `deep_point_mlp`, optional `input_tnet`). Setting `width_scale`
    allows parameter-matched ablations (`T2-4`) without changing code.
    """

    def __init__(
        self,
        input_channels: int = 3,
        use_input_tnet: bool = False,
        width_scale: float = 1.0,
        pooling: str = "max",
    ):
        super().__init__()
        self.pooling = validate_pooling(pooling)

        if use_input_tnet and input_channels != 3:
            raise ValueError("Input T-Net only transforms the three XYZ channels.")
        if width_scale <= 0:
            raise ValueError(f"width_scale must be > 0, got {width_scale}")

        local_dim = max(16, int(round(64 * width_scale)))
        mid_dim = max(32, int(round(128 * width_scale)))
        global_dim = max(64, int(round(1024 * width_scale)))

        self.use_input_tnet = use_input_tnet
        self.point_dim = local_dim
        self.global_dim = global_dim
        self.output_dim = local_dim + global_dim

        if use_input_tnet:
            self.input_tnet = InputTNet(k=3)

        self.local_mlp = nn.Sequential(
            nn.Conv1d(input_channels, local_dim, 1),
            nn.BatchNorm1d(local_dim),
            nn.ReLU(),
        )

        self.deep_point_mlp = nn.Sequential(
            nn.Conv1d(local_dim, mid_dim, 1),
            nn.BatchNorm1d(mid_dim),
            nn.ReLU(),
            nn.Conv1d(mid_dim, global_dim, 1),
            nn.BatchNorm1d(global_dim),
            nn.ReLU(),
        )
        # Native PointNet pooling is max; weighted is only built for pooling ablations.
        self.sw_pooling = build_weighted_pooling(self.pooling, global_dim)

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        input_transform = None

        if self.use_input_tnet:
            input_transform = self.input_tnet(x)
            x = torch.bmm(x.transpose(1, 2), input_transform).transpose(1, 2)

        local_features = self.local_mlp(x)          # (B, local_dim, N)
        deep_features = self.deep_point_mlp(local_features)  # (B, global_dim, N)
        global_feature = global_pool(deep_features, self.pooling, self.sw_pooling)  # (B, global_dim)

        return EncoderOutput(
            point_features=local_features,
            global_feature=global_feature,
            trans_matrix=input_transform,
        )

    def forward(self, x: torch.Tensor):
        out = self.encode(x)
        return out.get_dense_features(), out.trans_matrix
