import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput


def _make_norm(norm_type: str, channels: int, affine: bool = False) -> nn.Module:
    if norm_type == "instance":
        return nn.InstanceNorm1d(channels, affine=affine)
    if norm_type == "batch":
        return nn.BatchNorm1d(channels, affine=affine)
    raise ValueError(f"norm_type must be 'instance' or 'batch', got '{norm_type}'")


class MHOA(nn.Module):
    """Multi-Head Offset-Attention block with Pre-Norm, FFN, and fused SDPA support."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        attention_mode: str = "standard",
        share_qk: bool = True,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
        norm_type: str = "instance",
        norm_affine: bool = False,
        residual_scale: float = 1.0,
        ffn_ratio: int = 4,
        use_sdpa: bool = True,
        use_offset: bool = True,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        if (channels // 4) % num_heads != 0:
            raise ValueError(
                f"channels // 4 ({channels // 4}) must be divisible by num_heads ({num_heads})"
            )
        if attention_mode not in {"standard", "pct"}:
            raise ValueError(
                f"attention_mode must be 'standard' or 'pct', got '{attention_mode}'"
            )
        if ffn_ratio < 0 or not isinstance(ffn_ratio, int):
            raise ValueError(f"ffn_ratio must be a non-negative integer, got {ffn_ratio!r}")

        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.k_dim = (channels // 4) // num_heads
        self.v_dim = channels // num_heads
        self.attention_mode = attention_mode
        self.share_qk = share_qk
        self.residual_scale = residual_scale
        self.ffn_ratio = ffn_ratio
        self.use_sdpa = use_sdpa
        self.use_offset = bool(use_offset)

        # 1. Pre-Norm
        self.pre_norm_attn = _make_norm(norm_type, channels, affine=norm_affine)
        self.pre_norm_ffn = _make_norm(norm_type, channels, affine=norm_affine) if ffn_ratio > 0 else None

        # 2. Multi-Head projections (preserve q_conv/k_conv parameter names for checkpoints)
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        if share_qk:
            self.q_conv.weight = self.k_conv.weight
        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(attn_dropout)

        # 3. Output projection
        self.attn_out_conv = nn.Conv1d(channels, channels, 1)

        # 4. Feed-Forward Network (disabled cleanly when ffn_ratio == 0 for T2-2 ablations)
        if ffn_ratio > 0:
            ffn_channels = channels * ffn_ratio
            self.ffn = nn.Sequential(
                nn.Conv1d(channels, ffn_channels, 1),
                nn.GELU(),
                nn.Dropout(ffn_dropout),
                nn.Conv1d(ffn_channels, channels, 1),
            )
        else:
            self.ffn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, N = x.shape

        # ==========================================
        # BLOCK 1: MULTI-HEAD OFFSET ATTENTION
        # ==========================================
        x_norm = self.pre_norm_attn(x)

        q_proj = self.q_conv(x_norm)
        k_proj = q_proj if self.share_qk else self.k_conv(x_norm)
        v_proj = self.v_conv(x_norm)

        if self.attention_mode == "standard" and self.use_sdpa:
            # Contiguous (B, H, N, D) layout ensures stride(-1) == 1 so PyTorch
            # dispatches fused Memory-Efficient Attention instead of O(N^2) math.
            x_q = q_proj.view(B, self.num_heads, self.k_dim, N).transpose(-1, -2).contiguous()
            x_k = (
                x_q
                if self.share_qk
                else k_proj.view(B, self.num_heads, self.k_dim, N).transpose(-1, -2).contiguous()
            )
            x_v = v_proj.view(B, self.num_heads, self.v_dim, N).transpose(-1, -2).contiguous()
            drop_p = self.attn_dropout.p if self.training else 0.0
            x_r = F.scaled_dot_product_attention(x_q, x_k, x_v, dropout_p=drop_p)
            x_r = x_r.transpose(-1, -2).contiguous().reshape(B, C, N)
        else:
            x_q = q_proj.view(B, self.num_heads, self.k_dim, N).permute(0, 1, 3, 2)
            x_k = k_proj.view(B, self.num_heads, self.k_dim, N)
            x_v = v_proj.view(B, self.num_heads, self.v_dim, N)

            energy = torch.matmul(x_q, x_k) / (self.k_dim ** 0.5)
            attention = self.attn_dropout(self.softmax(energy))

            if self.attention_mode == "standard":
                x_r = torch.matmul(x_v, attention.transpose(-1, -2))
            else:
                # PCT-like column L1 renormalization after softmax
                attention = attention / (1e-9 + attention.sum(dim=2, keepdim=True))
                x_r = torch.matmul(x_v, attention)

            x_r = x_r.contiguous().reshape(B, C, N)

        attn_in = (x_norm - x_r) if self.use_offset else x_r
        attn_out = self.attn_out_conv(attn_in)
        x = x + (self.residual_scale * attn_out)

        # ==========================================
        # BLOCK 2: FEED-FORWARD NETWORK
        # ==========================================
        if self.ffn is not None and self.pre_norm_ffn is not None:
            x_ffn_norm = self.pre_norm_ffn(x)
            x = x + (self.residual_scale * self.ffn(x_ffn_norm))

        return x


class PCT_MHA(nn.Module):
    """PCT Encoder with Multi-Head Offset-Attention and Spatially Weighted Pooling."""

    def __init__(
        self,
        input_channels: int = 3,
        hidden_dim: int = 256,
        num_oa_layers: int = 14,
        num_heads: int = 8,
        attention_mode: str = "standard",
        share_qk: bool = True,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.0,
        norm_type: str = "instance",
        norm_affine: bool = False,
        residual_scale: float = 1.0,
        ffn_ratio: int = 4,
        use_sdpa: bool = True,
        use_offset: bool = True,
        pooling: str = "weighted",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pooling = validate_pooling(pooling)
        self.point_dim = hidden_dim
        self.global_dim = hidden_dim
        self.output_dim = hidden_dim * 2

        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=1)
        self.conv2 = nn.Conv1d(64, hidden_dim, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.oa_layers = nn.ModuleList(
            [
                MHOA(
                    hidden_dim,
                    num_heads=num_heads,
                    attention_mode=attention_mode,
                    share_qk=share_qk,
                    attn_dropout=attn_dropout,
                    ffn_dropout=ffn_dropout,
                    norm_type=norm_type,
                    norm_affine=norm_affine,
                    residual_scale=residual_scale,
                    ffn_ratio=ffn_ratio,
                    use_sdpa=use_sdpa,
                    use_offset=use_offset,
                )
                for _ in range(num_oa_layers)
            ]
        )

        self.sw_pooling = build_weighted_pooling(self.pooling, hidden_dim)

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        for oa in self.oa_layers:
            x = oa(x)

        point_features = x
        global_feature = global_pool(point_features, self.pooling, self.sw_pooling)
        return EncoderOutput(
            point_features=point_features,
            global_feature=global_feature,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x).get_dense_features()
