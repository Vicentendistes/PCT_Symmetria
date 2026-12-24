"""Deep Residual PointNet family: pure encoder-matched, iterative Global Context, and ISAB.

Provides three clean architectural controls bridging plain PointNet (zero interaction,
0.14M encoder) and PCT-MHA (all-to-all O(N^2) attention):
  1. ``global_context="none"``     -> ResPointNet-Deep (encoder-matched residual MLP, zero interaction)
  2. ``global_context="gc_concat"`` -> DeepSets-style iterative [max; mean] injection per layer (O(N))
  3. ``global_context="gc_film"``   -> FiLM global modulation gamma(g)*x + beta(g) per layer (O(N))
  4. ``global_context="isab"``      -> Set Transformer Induced Set Attention Block (O(N*m), Lee et al. 2019)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.encoders.point_ops import UmbrellaRepSurf
from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput

VALID_GLOBAL_CONTEXTS = ("none", "gc_concat", "gc_film", "isab")


def _make_norm(norm_type: str, channels: int) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm1d(channels)
    if norm_type == "instance":
        return nn.InstanceNorm1d(channels, affine=True)
    if norm_type == "layer":
        # GroupNorm(1, C) is exact LayerNorm over channels for (B, C, N) tensors
        return nn.GroupNorm(1, channels)
    raise ValueError(f"norm_type must be 'batch', 'instance', or 'layer', got {norm_type!r}")


class _ISABInteraction(nn.Module):
    """Induced Set Attention Block (Lee et al., ICML 2019) using fused PyTorch SDPA."""

    def __init__(
        self,
        channels: int,
        num_inducing: int = 32,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.dropout = dropout

        self.inducing = nn.Parameter(torch.randn(1, num_inducing, channels) * 0.02)
        self.norm_h = nn.LayerNorm(channels)

        # Stage 1: I attends to X -> H (B, m, C)
        self.q1 = nn.Linear(channels, channels, bias=False)
        self.kv1 = nn.Linear(channels, channels * 2, bias=False)
        self.o1 = nn.Linear(channels, channels)

        # Stage 2: X attends to H -> delta X (B, N, C)
        self.q2 = nn.Linear(channels, channels, bias=False)
        self.kv2 = nn.Linear(channels, channels * 2, bias=False)
        self.o2 = nn.Linear(channels, channels)

    def _mha(self, q_in: torch.Tensor, kv_in: torch.Tensor, q_proj, kv_proj, o_proj) -> torch.Tensor:
        B, Nq, C = q_in.shape
        Nk = kv_in.shape[1]
        q = q_proj(q_in).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        kv = kv_proj(kv_in).view(B, Nk, 2, self.num_heads, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2).contiguous()
        v = kv[:, :, 1].transpose(1, 2).contiguous()
        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).contiguous().view(B, Nq, C)
        return o_proj(out)

    def forward(self, x_bcn: torch.Tensor) -> torch.Tensor:
        x_bnc = x_bcn.transpose(1, 2)  # (B, N, C)
        B = x_bnc.shape[0]
        ind = self.inducing.expand(B, -1, -1)
        h = ind + self._mha(ind, x_bnc, self.q1, self.kv1, self.o1)
        h = self.norm_h(h)
        out = self._mha(x_bnc, h, self.q2, self.kv2, self.o2)
        return out.transpose(1, 2)


class ResPointBlock(nn.Module):
    """Pre-norm residual pointwise MLP block with optional O(N) / O(Nm) global context."""

    def __init__(
        self,
        channels: int,
        ffn_ratio: int = 2,
        norm_type: str = "batch",
        dropout: float = 0.0,
        global_context: str = "none",
        isab_inducing: int = 32,
        isab_heads: int = 8,
    ) -> None:
        super().__init__()
        if global_context not in VALID_GLOBAL_CONTEXTS:
            raise ValueError(
                f"global_context must be one of {VALID_GLOBAL_CONTEXTS}, got {global_context!r}"
            )
        self.global_context = global_context
        self.norm1 = _make_norm(norm_type, channels)

        if global_context == "gc_concat":
            self.gc_proj = nn.Conv1d(channels * 3, channels, 1)
        elif global_context == "gc_film":
            self.film = nn.Sequential(
                nn.Linear(channels * 2, channels),
                nn.GELU(),
                nn.Linear(channels, channels * 2),
            )
            # Initialize near identity: gamma_delta=0, beta=0
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        elif global_context == "isab":
            self.isab = _ISABInteraction(
                channels=channels,
                num_inducing=isab_inducing,
                num_heads=isab_heads,
                dropout=dropout,
            )

        hidden = channels * ffn_ratio
        self.norm2 = _make_norm(norm_type, channels)
        self.ffn = nn.Sequential(
            nn.Conv1d(channels, hidden, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.global_context != "none":
            h = self.norm1(x)
            if self.global_context == "gc_concat":
                g_max = h.amax(dim=2, keepdim=True)
                g_mean = h.mean(dim=2, keepdim=True)
                g_exp = torch.cat([g_max, g_mean], dim=1).expand(-1, -1, h.shape[2])
                x = x + self.gc_proj(torch.cat([h, g_exp], dim=1))
            elif self.global_context == "gc_film":
                g = torch.cat([h.amax(dim=2), h.mean(dim=2)], dim=1)  # (B, 2C)
                gamma, beta = self.film(g).chunk(2, dim=1)
                x = x + h * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
            else:  # isab
                x = x + self.isab(h)

        x = x + self.ffn(self.norm2(x))
        return x


class ResPointNetEncoder(nn.Module):
    """Deep encoder-matched PointNet with optional O(N) global context or O(Nm) ISAB.

    Default configuration (``hidden_dim=256, depth=8, ffn_ratio=4``) puts ~4.2M
    parameters directly in the encoder (>80% of total model size, matching E14/L6-global)
    while projecting cleanly to ``point_dim=global_dim=hidden_dim``.
    """

    def __init__(
        self,
        input_channels: int = 3,
        hidden_dim: int = 256,
        depth: int = 8,
        ffn_ratio: int = 4,
        norm_type: str = "batch",
        dropout: float = 0.0,
        global_context: str = "none",
        isab_inducing: int = 32,
        isab_heads: int = 8,
        use_repsurf: bool = False,
        repsurf_k: int = 8,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        self.pooling = validate_pooling(pooling)
        self.use_repsurf = use_repsurf
        self.global_context = global_context
        self.point_dim = hidden_dim
        self.global_dim = hidden_dim
        self.output_dim = hidden_dim * 2

        in_ch = input_channels
        if use_repsurf:
            if input_channels < 3:
                raise ValueError("RepSurf requires at least 3 XYZ input channels.")
            self.repsurf = UmbrellaRepSurf(k_neighbors=repsurf_k, out_channels=10)
            in_ch += self.repsurf.out_channels
        else:
            self.repsurf = None

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, 1, bias=False),
            _make_norm(norm_type, 64),
            nn.GELU(),
            nn.Conv1d(64, hidden_dim, 1, bias=False),
            _make_norm(norm_type, hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                ResPointBlock(
                    channels=hidden_dim,
                    ffn_ratio=ffn_ratio,
                    norm_type=norm_type,
                    dropout=dropout,
                    global_context=global_context,
                    isab_inducing=isab_inducing,
                    isab_heads=isab_heads,
                )
                for _ in range(depth)
            ]
        )
        self.out_norm = _make_norm(norm_type, hidden_dim)
        self.sw_pooling = build_weighted_pooling(self.pooling, hidden_dim)

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        if self.repsurf is not None:
            surf = self.repsurf(x[:, :3, :])
            x = torch.cat([x, surf], dim=1)
        feat = self.stem(x)
        for blk in self.blocks:
            feat = blk(feat)
        point_features = self.out_norm(feat)
        global_feature = global_pool(point_features, self.pooling, self.sw_pooling)
        return EncoderOutput(
            point_features=point_features,
            global_feature=global_feature,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()
