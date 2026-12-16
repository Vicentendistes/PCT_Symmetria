"""Modular symmetry plane prediction heads (global, cross-attention query, etc.)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalPlaneHead(nn.Module):
    """Predict M global plane candidates directly from a single shape vector ``(B, C_g)``.

    Output shapes match the dense convention with ``N_pred = 1``:
        - pred_normals: ``(B, 1, M, 3)`` unit vectors (fp32)
        - pred_confs:   ``(B, 1, M)``    logits or probabilities (fp32)
        - pred_center:  ``(B, 1, 3)``    shared plane anchor/center (fp32)
    """

    def __init__(
        self,
        in_dim: int,
        M_symmetries: int = 32,
        use_conf_logits: bool = False,
    ) -> None:
        super().__init__()
        self.M = M_symmetries
        self.use_conf_logits = use_conf_logits

        self.normal_head = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, self.M * 3),
        )
        conf_layers: list[nn.Module] = [
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, self.M),
        ]
        if not use_conf_logits:
            conf_layers.append(nn.Sigmoid())
        self.conf_head = nn.Sequential(*conf_layers)

        self.center_head = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, global_feature: torch.Tensor):
        B = global_feature.size(0)
        # Keep head outputs & normalization in fp32 for <1° geometric precision under AMP
        with torch.amp.autocast(device_type=global_feature.device.type, enabled=False):
            feat = global_feature.float()
            pred_normals = self.normal_head(feat).reshape(B, 1, self.M, 3)
            pred_normals = F.normalize(pred_normals, dim=-1, eps=1e-8)
            pred_confs = self.conf_head(feat).unsqueeze(1)    # (B, 1, M)
            pred_center = self.center_head(feat).unsqueeze(1)  # (B, 1, 3)
        return pred_normals, pred_confs, pred_center


class QueryAttentionPlaneHead(nn.Module):
    """DETR-style cross-attention head: M learned queries attend to point features.

    Avoids per-point voting / DBSCAN while retaining access to all N point descriptors
    instead of squeezing the cloud through a single global bottleneck (`T2-6`).
    Output shapes match ``N_pred = 1``: ``(B, 1, M, 3)``, ``(B, 1, M)``, ``(B, 1, 3)``.
    """

    def __init__(
        self,
        point_dim: int,
        global_dim: int,
        M_symmetries: int = 32,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.0,
        use_conf_logits: bool = False,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.M = M_symmetries
        self.use_conf_logits = use_conf_logits

        self.memory_proj = nn.Sequential(
            nn.Linear(point_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.slot_queries = nn.Parameter(torch.randn(1, M_symmetries, d_model) * 0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.normal_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 3),
        )
        conf_layers: list[nn.Module] = [
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        ]
        if not use_conf_logits:
            conf_layers.append(nn.Sigmoid())
        self.conf_proj = nn.Sequential(*conf_layers)

        self.center_head = nn.Sequential(
            nn.Linear(global_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, point_features: torch.Tensor, global_feature: torch.Tensor):
        B = point_features.size(0)
        memory = self.memory_proj(point_features.transpose(1, 2))  # (B, N, d_model)
        queries = self.slot_queries.expand(B, -1, -1)              # (B, M, d_model)
        decoded = self.decoder(queries, memory)                    # (B, M, d_model)

        with torch.amp.autocast(device_type=point_features.device.type, enabled=False):
            dec_f = decoded.float()
            glob_f = global_feature.float()
            pred_normals = self.normal_proj(dec_f).unsqueeze(1)    # (B, 1, M, 3)
            pred_normals = F.normalize(pred_normals, dim=-1, eps=1e-8)
            pred_confs = self.conf_proj(dec_f).squeeze(-1).unsqueeze(1)  # (B, 1, M)
            pred_center = self.center_head(glob_f).unsqueeze(1)    # (B, 1, 3)

        return pred_normals, pred_confs, pred_center
