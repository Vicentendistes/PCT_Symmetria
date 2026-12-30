from __future__ import annotations

import inspect
import math
from typing import Any, Optional

import lightning
import torch
import torch.nn.functional as F

from src.model.DenseSymmetryNet import DenseSymmetryNet
from src.model.losses.SymPointLoss import SymPointLoss


def sample_random_so3_matrices(batch_size: int, device: torch.device) -> torch.Tensor:
    """Sample exact Haar-uniform 3D rotation matrices in SO(3) via normalized Gaussian quaternions."""
    q = torch.randn((batch_size, 4), device=device, dtype=torch.float32)
    q = F.normalize(q, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(batch_size, 3, 3)


class CosineThenFloorLR(torch.optim.lr_scheduler.CosineAnnealingLR):
    """CosineAnnealingLR that stays at eta_min after T_max instead of climbing back up.

    A resumed run restores T_max from its checkpoint, so extending it with a larger max_epochs
    ran past T_max, where the periodic cosine rises again. Identical to the parent up to T_max.
    """

    def get_lr(self):
        if self.last_epoch > self.T_max:
            return [self.eta_min for _ in self.base_lrs]
        return super().get_lr()


class WarmupCosineFactor:
    """Closed-form LR factor: linear per-epoch warmup times a cosine that ends at `floor`.

    It is an object, not a closure, because LambdaLR saves the attributes of callable objects:
    a run extended with a larger max_epochs restores its original `total` and stays at the floor.
    """

    def __init__(self, total: int, warmup_epochs: int, floor: float) -> None:
        self.total = total
        self.warmup_epochs = warmup_epochs
        self.floor = floor

    def __call__(self, epoch: int) -> float:
        progress = min(epoch, self.total) / self.total
        cosine = self.floor + (1.0 - self.floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        warm = min(1.0, (epoch + 1) / self.warmup_epochs) if self.warmup_epochs > 0 else 1.0
        return warm * cosine


class LightningSymmetryModel(lightning.LightningModule):
    """Unified LightningModule for dense, global, and query-attention symmetry plane detection."""

    def __init__(
        self,
        encoder_type: str = "PCT_MHA",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        amount_of_plane_normals_predicted: int = 32,
        w_conf: float = 1.0,
        w_vec: float = 1.0,
        w_cent: float = 1.0,
        w_rsd: float = 0.3,
        cent_mode: str = "origin",
        cent_reg_weight: float = 0.0,
        input_channels: int = 3,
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
        mha_use_offset: bool = True,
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
        fused_optimizer: bool = True,
        compile_model: bool = False,
        debug_nan_grads: bool = False,
        gpu_random_rotation: bool = False,
        warmup_epochs: int = 0,
        lr_schedule_epochs: int | None = None,
    ) -> None:
        super().__init__()
        # Defensive float casts protect against PyYAML 1.1 parsing e.g. '1e-4' as str
        learning_rate = float(learning_rate)
        weight_decay = float(weight_decay)
        w_conf = float(w_conf)
        w_vec = float(w_vec)
        w_cent = float(w_cent)
        w_rsd = float(w_rsd)
        cent_reg_weight = float(cent_reg_weight)
        mha_attn_dropout = float(mha_attn_dropout)
        mha_ffn_dropout = float(mha_ffn_dropout)
        mha_residual_scale = float(mha_residual_scale)
        pointnet_width_scale = float(pointnet_width_scale)
        query_head_dropout = float(query_head_dropout)
        self.save_hyperparameters()

        self.net = DenseSymmetryNet(
            encoder_type=encoder_type,
            input_channels=input_channels,
            M_symmetries=amount_of_plane_normals_predicted,
            hidden_dim=hidden_dim,
            num_oa_layers=num_oa_layers,
            num_heads=num_heads,
            mha_attention_mode=mha_attention_mode,
            mha_share_qk=mha_share_qk,
            mha_attn_dropout=mha_attn_dropout,
            mha_ffn_dropout=mha_ffn_dropout,
            mha_norm_type=mha_norm_type,
            mha_norm_affine=mha_norm_affine,
            mha_residual_scale=mha_residual_scale,
            mha_ffn_ratio=mha_ffn_ratio,
            mha_use_sdpa=mha_use_sdpa,
            mha_use_offset=mha_use_offset,
            use_conf_logits=use_conf_logits,
            head_type=head_type,
            pointnet_use_input_tnet=pointnet_use_input_tnet,
            pointnet_width_scale=pointnet_width_scale,
            query_head_dim=query_head_dim,
            query_head_heads=query_head_heads,
            query_head_layers=query_head_layers,
            query_head_dropout=query_head_dropout,
            encoder_pooling=encoder_pooling,
            encoder_kwargs=encoder_kwargs,
        )
        # Record the *effective* pooling (never None) so every new checkpoint states it.
        self.hparams["encoder_pooling"] = self.net.encoder_pooling

        self.loss_fn = SymPointLoss(
            w_conf=w_conf,
            w_vec=w_vec,
            w_cent=w_cent,
            w_rsd=w_rsd,
            conf_from_logits=use_conf_logits,
            cent_mode=cent_mode,
            cent_reg_weight=cent_reg_weight,
        )

        self.lr = learning_rate
        self._compiled_net: Optional[Any] = None

    def setup(self, stage: str) -> None:
        if stage == "fit" and self.hparams.compile_model and self._compiled_net is None:
            self._compiled_net = torch.compile(self.net)

    def _run_net(self, points_input: torch.Tensor):
        module = self._compiled_net if (self.training and self._compiled_net is not None) else self.net
        return module(points_input)

    def configure_optimizers(self):
        opt_kwargs: dict[str, Any] = {
            "lr": self.lr,
            "weight_decay": self.hparams.weight_decay,
        }
        use_fused = (
            self.hparams.fused_optimizer
            and self.device.type == "cuda"
            and "fused" in inspect.signature(torch.optim.AdamW).parameters
        )
        # Lightning MixedPrecisionPlugin (16-mixed, bf16-mixed) + gradient_clip_val
        # rejects AdamW(fused=True) in Lightning 2.1.x even when scaler is None.
        if use_fused and getattr(self, "_trainer", None) is not None and self.trainer.gradient_clip_val:
            precision_plugin = getattr(self.trainer, "precision_plugin", None)
            scaler = getattr(precision_plugin, "scaler", None)
            precision_str = str(getattr(self.trainer, "precision", "") or "")
            plugin_name = type(precision_plugin).__name__ if precision_plugin is not None else ""
            if scaler is not None or "16" in precision_str or "Mixed" in plugin_name:
                use_fused = False
        if use_fused:
            opt_kwargs["fused"] = True

        optimizer = torch.optim.AdamW(self.parameters(), **opt_kwargs)

        trainer = getattr(self, "_trainer", None)
        max_epochs = max(1, int(getattr(trainer, "max_epochs", 200) or 200))
        warmup_epochs = int(getattr(self.hparams, "warmup_epochs", 0) or 0)
        schedule_epochs = getattr(self.hparams, "lr_schedule_epochs", None)
        if warmup_epochs <= 0 and schedule_epochs is None:
            # Default path: cosine over the trainer's max_epochs.
            scheduler = CosineThenFloorLR(
                optimizer,
                T_max=max_epochs,
                eta_min=1e-6,
            )
        else:
            # Closed-form cosine over `lr_schedule_epochs` (decoupled from max_epochs, so a
            # truncated diagnostic run follows the same LR as the full run) times a linear
            # per-epoch warmup: factor (e+1)/warmup for the first `warmup_epochs` epochs.
            lr_factor = WarmupCosineFactor(
                total=max(1, int(schedule_epochs or max_epochs)),
                warmup_epochs=warmup_epochs,
                floor=min(1.0, 1e-6 / float(self.lr)),
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val_loss",
            },
        }

    def forward(self, x: torch.Tensor):
        if x.shape[1] != 3:
            x = x.transpose(1, 2)
        pred_n, pred_c, pred_cent = self.net(x)
        if self.hparams.use_conf_logits:
            pred_c = torch.sigmoid(pred_c)
        return pred_n, pred_c, pred_cent

    def _apply_gpu_rotation(
        self,
        points: torch.Tensor,
        gt_padded: Optional[torch.Tensor],
        gt_normals_list: Optional[list[Optional[torch.Tensor]]],
    ):
        R = sample_random_so3_matrices(points.shape[0], points.device)
        Rt = R.transpose(1, 2)
        points = torch.bmm(points, Rt)

        if gt_padded is not None and gt_padded.shape[1] > 0:
            gn = torch.bmm(gt_padded[..., 0:3], Rt)
            gp = torch.bmm(gt_padded[..., 3:6], Rt)
            gt_padded = torch.cat((gn, gp), dim=-1)

        if gt_normals_list is not None:
            rotated = []
            for b, g in enumerate(gt_normals_list):
                if g is None or g.shape[0] == 0:
                    rotated.append(g)
                else:
                    gn = g[:, 0:3] @ Rt[b]
                    gp = g[:, 3:6] @ Rt[b]
                    rotated.append(torch.cat((gn, gp), dim=1))
            gt_normals_list = rotated

        return points, gt_padded, gt_normals_list

    def _unpack_batch(self, batch):
        if isinstance(batch, dict):
            points = batch["points"].to(device=self.device, dtype=torch.float32, non_blocking=True)
            gt_padded = batch["planar_symmetries"].to(
                device=self.device, dtype=torch.float32, non_blocking=True
            )
            gt_mask = batch["planar_mask"].to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
            return points, None, gt_padded, gt_mask

        # Legacy SymDatasetBatcher compatibility
        points = torch.stack(batch.get_points()).to(self.device).float()
        gt_raw = batch.get_plane_syms()
        gt_normals = [t.to(self.device).float() if t is not None else None for t in gt_raw]
        return points, gt_normals, None, None

    def _loss_diagnostic_context(self, batch, step_tag: str) -> dict:
        """Extra facts for the non-finite diagnostic in SymPointLoss (built only on failure)."""
        ctx: dict = {"step_tag": step_tag}
        try:
            ctx["epoch"] = int(self.current_epoch)
            ctx["global_step"] = int(self.global_step)
        except Exception:
            pass
        try:
            scaler = getattr(self.trainer.precision_plugin, "scaler", None)
            ctx["grad_scaler_scale"] = float(scaler.get_scale()) if scaler is not None else None
        except Exception:
            ctx["grad_scaler_scale"] = None
        if isinstance(batch, dict) and batch.get("shape_ids") is not None:
            ctx["shape_ids"] = list(batch["shape_ids"])
        return ctx

    def _step(self, batch, step_tag: str) -> torch.Tensor:
        points, gt_normals, gt_padded, gt_mask = self._unpack_batch(batch)

        if step_tag == "train" and self.hparams.gpu_random_rotation:
            points, gt_padded, gt_normals = self._apply_gpu_rotation(
                points, gt_padded, gt_normals
            )

        gt_centers = torch.zeros((points.shape[0], 3), device=self.device, dtype=torch.float32)
        points_input = points.transpose(1, 2).contiguous()

        pred_n, pred_c, pred_cent = self._run_net(points_input)

        loss = self.loss_fn(
            points=points,
            pred_normals=pred_n,
            pred_confs=pred_c,
            pred_centers=pred_cent,
            gt_normals_list=gt_normals,
            gt_centers=gt_centers,
            gt_padded=gt_padded,
            gt_mask=gt_mask,
            diagnostic_context=lambda: self._loss_diagnostic_context(batch, step_tag),
        )

        # Epoch mean for both stages (train used to be the last step's value).
        self.log(
            f"{step_tag}_loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=points.shape[0],
            sync_dist=True,
        )
        components = getattr(self.loss_fn, "last_components", None)
        if step_tag in ("train", "val") and components:
            for name, value in components.items():
                self.log(
                    f"{step_tag}_loss_{name}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    batch_size=points.shape[0],
                    sync_dist=True,
                )
        return loss

    def on_before_optimizer_step(self, optimizer) -> None:
        # Global gradient L2 norm before clipping (Lightning unscales AMP grads before this hook).
        grads = [p.grad.detach() for p in self.parameters() if p.grad is not None]
        if not grads:
            return
        norm = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])
        )
        if torch.isfinite(norm):
            self.log("grad_norm", norm, on_step=False, on_epoch=True)
            self.log("grad_norm_max", norm, on_step=False, on_epoch=True, reduce_fx="max")
        else:
            # AMP overflow step (skipped by the GradScaler): count it instead of poisoning the mean.
            self.log("amp_nonfinite_steps", 1.0, on_step=False, on_epoch=True, reduce_fx="sum")

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        points, _, _, _ = self._unpack_batch(batch)
        points_input = points.transpose(1, 2).contiguous()
        pred_n, pred_c, pred_cent = self.net(points_input)
        if self.hparams.use_conf_logits:
            pred_c = torch.sigmoid(pred_c)
        return batch, pred_n, pred_c, pred_cent

    def on_after_backward(self) -> None:
        if not self.hparams.debug_nan_grads:
            return
        for name, param in self.net.named_parameters():
            if param.grad is not None and param.grad.isnan().any():
                print(f"[NaN gradient alert] {name}")
