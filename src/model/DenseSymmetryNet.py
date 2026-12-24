from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.heads.plane_heads import (
    GlobalPlaneHead,
    QueryAttentionPlaneHead,
    VNDensePlaneHead,
)


VALID_HEAD_TYPES = ("dense", "global", "query_attn", "vn_dense")


class DenseSymmetryNet(nn.Module):
    """Modular symmetry plane network decoupling point-cloud encoders from prediction heads.

    Supports ``head_type="dense"`` (default, 100% state_dict-compatible with all thesis
    checkpoints), ``head_type="global"`` (fair global baseline using the exact same
    encoder/loss/protocol as dense models), and ``head_type="query_attn"`` (DETR-style
    cross-attention set prediction without DBSCAN).
    """

    def __init__(
        self,
        encoder_type: str = "PCT_MHA",
        input_channels: int = 3,
        M_symmetries: int = 32,
        hidden_dim: int = 256,
        num_oa_layers: int = 14,
        num_heads: int = 8,
        mha_attention_mode: str = "standard",
        mha_share_qk: bool = True,
        mha_attn_dropout: float = 0.0,
        mha_ffn_dropout: float = 0.0,
        mha_norm_type: str = "instance",
        mha_norm_affine: bool = False,
        mha_residual_scale: float = 1.0,
        mha_ffn_ratio: int = 4,
        mha_use_sdpa: bool = True,
        use_conf_logits: bool = False,
        head_type: str = "dense",
        pointnet_use_input_tnet: bool = False,
        pointnet_width_scale: float = 1.0,
        query_head_dim: int = 256,
        query_head_heads: int = 8,
        query_head_layers: int = 2,
        query_head_dropout: float = 0.0,
        encoder_pooling: str | None = None,
        encoder_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if head_type not in VALID_HEAD_TYPES:
            raise ValueError(
                f"head_type must be one of {VALID_HEAD_TYPES}, got {head_type!r}"
            )

        self.M = M_symmetries
        self.encoder_type = encoder_type
        self.use_conf_logits = use_conf_logits
        self.head_type = head_type
        self.encoder_returns_transform = False
        # None -> each encoder keeps its native pooling (PCT family: weighted, PointNet: max),
        # so thesis checkpoints (no `encoder_pooling` hparam) rebuild the exact same network.
        enc_kwargs = {} if encoder_pooling is None else {"pooling": encoder_pooling}

        # ==========================================
        # 1. ENCODER SELECTION
        # ==========================================
        if encoder_type == "PCT":
            from src.model.encoders.PCT import PCT

            self.encoder = PCT(input_channels, hidden_dim, num_oa_layers, **enc_kwargs)
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "PCT_TNet":
            from src.model.encoders.PCT_TNet import PCT_TNet

            self.encoder = PCT_TNet(input_channels, hidden_dim, num_oa_layers, **enc_kwargs)
            self.encoder_output_dim = self.encoder.output_dim
            self.encoder_returns_transform = True

        elif encoder_type == "PCT_MultiScale":
            from src.model.encoders.PCT_MultiScale import PCT_MultiScale

            self.encoder = PCT_MultiScale(input_channels, hidden_dim, num_oa_layers, **enc_kwargs)
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "PCT_MHA":
            from src.model.encoders.PCT_MHA import PCT_MHA

            self.encoder = PCT_MHA(
                input_channels=input_channels,
                hidden_dim=hidden_dim,
                num_oa_layers=num_oa_layers,
                num_heads=num_heads,
                attention_mode=mha_attention_mode,
                share_qk=mha_share_qk,
                attn_dropout=mha_attn_dropout,
                ffn_dropout=mha_ffn_dropout,
                norm_type=mha_norm_type,
                norm_affine=mha_norm_affine,
                residual_scale=mha_residual_scale,
                ffn_ratio=mha_ffn_ratio,
                use_sdpa=mha_use_sdpa,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type in ("PointNetDense", "PointNet"):
            from src.model.encoders.PointNetDense import DensePointNetEncoder

            self.encoder = DensePointNetEncoder(
                input_channels=input_channels,
                use_input_tnet=pointnet_use_input_tnet,
                width_scale=pointnet_width_scale,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim
            self.encoder_returns_transform = True

        elif encoder_type == "ResPointNet":
            from src.model.encoders.ResPointNet import ResPointNetEncoder

            kw = dict(encoder_kwargs or {})
            kw.setdefault("hidden_dim", hidden_dim)
            self.encoder = ResPointNetEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "DGCNN":
            from src.model.encoders.DGCNN import DGCNNEncoder

            kw = dict(encoder_kwargs or {})
            self.encoder = DGCNNEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "PointNetPP":
            from src.model.encoders.PointNetPP import PointNetPPEncoder

            kw = dict(encoder_kwargs or {})
            kw.setdefault("use_fp", head_type == "dense")
            self.encoder = PointNetPPEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "PointNeXt":
            from src.model.encoders.PointNeXt import PointNeXtEncoder

            kw = dict(encoder_kwargs or {})
            kw.setdefault("use_fp", head_type == "dense")
            self.encoder = PointNeXtEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "PointMLP":
            from src.model.encoders.PointMLP import PointMLPEncoder

            kw = dict(encoder_kwargs or {})
            kw.setdefault("use_fp", head_type == "dense")
            self.encoder = PointMLPEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "PointMetaBase":
            from src.model.encoders.PointMetaBase import PointMetaBaseEncoder

            kw = dict(encoder_kwargs or {})
            kw.setdefault("use_fp", head_type == "dense")
            self.encoder = PointMetaBaseEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "VN_PointNet":
            from src.model.encoders.VectorNeurons import VNPointNetEncoder

            kw = dict(encoder_kwargs or {})
            self.encoder = VNPointNetEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        elif encoder_type == "VN_DGCNN":
            from src.model.encoders.VectorNeurons import VNDGCNNEncoder

            kw = dict(encoder_kwargs or {})
            self.encoder = VNDGCNNEncoder(
                input_channels=input_channels,
                **kw,
                **enc_kwargs,
            )
            self.encoder_output_dim = self.encoder.output_dim

        else:
            raise ValueError(f"Encoder '{encoder_type}' is not supported.")

        # Effective pooling (resolved native default or explicit override), for traceability.
        self.encoder_pooling = self.encoder.pooling

        # ==========================================
        # 2. PREDICTION HEADS
        # ==========================================
        if head_type == "dense":
            # Keep exact top-level attribute names (`normal_head`, `conf_head`, `center_head`)
            # so every existing thesis checkpoint loads with strict=True without migration.
            concat_dim = self.encoder_output_dim
            self.normal_head = nn.Sequential(
                nn.Conv1d(concat_dim, 512, 1),
                nn.ReLU(),
                nn.Conv1d(512, 256, 1),
                nn.ReLU(),
                nn.Conv1d(256, self.M * 3, 1),
            )
            conf_layers: list[nn.Module] = [
                nn.Conv1d(concat_dim, 512, 1),
                nn.ReLU(),
                nn.Conv1d(512, 256, 1),
                nn.ReLU(),
                nn.Conv1d(256, self.M, 1),
            ]
            if not self.use_conf_logits:
                conf_layers.append(nn.Sigmoid())
            self.conf_head = nn.Sequential(*conf_layers)
            self.center_head = nn.Sequential(
                nn.Conv1d(concat_dim, 256, 1),
                nn.ReLU(),
                nn.Conv1d(256, 64, 1),
                nn.ReLU(),
                nn.Conv1d(64, 3, 1),
            )
            self.head = None

        elif head_type == "global":
            self.head = GlobalPlaneHead(
                in_dim=self.encoder.global_dim,
                M_symmetries=self.M,
                use_conf_logits=self.use_conf_logits,
            )

        elif head_type == "query_attn":
            self.head = QueryAttentionPlaneHead(
                point_dim=self.encoder.point_dim,
                global_dim=self.encoder.global_dim,
                M_symmetries=self.M,
                d_model=query_head_dim,
                num_heads=query_head_heads,
                num_layers=query_head_layers,
                dropout=query_head_dropout,
                use_conf_logits=self.use_conf_logits,
            )

        elif head_type == "vn_dense":
            equiv_dim = getattr(self.encoder, "equiv_point_dim", None)
            if equiv_dim is None:
                raise ValueError(
                    f"head_type='vn_dense' requires a Vector Neurons encoder (VN_PointNet / VN_DGCNN), got {encoder_type!r}"
                )
            self.head = VNDensePlaneHead(
                equiv_dim=equiv_dim,
                inv_dim=self.encoder.point_dim,
                M_symmetries=self.M,
                use_conf_logits=self.use_conf_logits,
            )

    def forward(self, x: torch.Tensor):
        batch_size = x.size(0)
        num_points = x.size(2)

        # 1. Encode point cloud into unified EncoderOutput
        enc_out = self.encoder.encode(x)
        trans_matrix = enc_out.trans_matrix

        # 2. Predict symmetry planes via selected head
        if self.head_type == "dense":
            features = enc_out.get_dense_features()
            # Run dense head outputs & normalization in fp32 so mixed precision
            # (bf16/fp16) never degrades angular accuracy around the 1° threshold.
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                feat_f = features.float()
                pred_normals = self.normal_head(feat_f)
                pred_normals = pred_normals.permute(0, 2, 1).reshape(
                    batch_size,
                    num_points,
                    self.M,
                    3,
                )
                pred_normals = F.normalize(pred_normals, dim=-1, eps=1e-8)

                pred_confs = self.conf_head(feat_f).permute(0, 2, 1)
                pred_center = self.center_head(feat_f).permute(0, 2, 1)

        elif self.head_type == "global":
            pred_normals, pred_confs, pred_center = self.head(enc_out.get_global_feature())

        elif self.head_type == "query_attn":
            pred_normals, pred_confs, pred_center = self.head(
                enc_out.point_features,
                enc_out.get_global_feature(),
            )

        else:  # vn_dense
            if enc_out.equivariant_points is None or enc_out.point_features is None:
                raise RuntimeError("vn_dense head requires equivariant_points and point_features from encoder.")
            pred_normals, pred_confs, pred_center = self.head(
                enc_out.equivariant_points,
                enc_out.point_features,
            )

        # 3. Map predictions back to input coordinate frame when a T-Net was used
        if trans_matrix is not None:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                t_f = trans_matrix.float()
                inv_matrix = torch.linalg.inv(t_f)
                pred_center = torch.bmm(pred_center, inv_matrix)

                normal_matrix = t_f.transpose(1, 2)
                n_pred_points = pred_normals.size(1)
                pred_normals_flat = pred_normals.reshape(
                    batch_size,
                    n_pred_points * self.M,
                    3,
                )
                pred_normals_flat = torch.bmm(pred_normals_flat, normal_matrix)
                pred_normals = pred_normals_flat.reshape(
                    batch_size,
                    n_pred_points,
                    self.M,
                    3,
                )
                pred_normals = F.normalize(pred_normals, dim=-1, eps=1e-8)

        return pred_normals, pred_confs, pred_center
