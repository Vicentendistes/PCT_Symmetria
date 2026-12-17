from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


VALID_CENT_MODES = ("origin", "plane")


class SymPointLoss(nn.Module):
    """Vectorized Hungarian-matched symmetry plane loss (dense N_pred=N or global N_pred=1).

    Mathematically identical to the thesis SymPointLoss (max diff ~1e-7 in fp32) when
    ``cent_mode="origin"``, while eliminating per-sample GPU->CPU syncs by computing all
    B cost matrices on GPU in one batched op, doing a single CPU transfer for the B small
    (M x K) Hungarian problems, and vectorizing L_conf, L_vec, L_cent, and L_RSD across
    the batch.

    When ``cent_mode="plane"``, ``L_cent`` supervises the point-to-plane distance from the
    predicted anchor ``pred_centers`` to each valid ground-truth plane ``(G_p, G_n)``,
    avoiding the origin-centered bias on off-origin symmetry planes (with an optional mild
    L1 anchor regularizer ``cent_reg_weight`` to prevent drift along the plane).
    """

    def __init__(
        self,
        w_conf: float = 1.0,
        w_vec: float = 1.0,
        w_cent: float = 1.0,
        w_rsd: float = 0.3,
        conf_from_logits: bool = False,
        cent_mode: str = "origin",
        cent_reg_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if cent_mode not in VALID_CENT_MODES:
            raise ValueError(
                f"cent_mode must be one of {VALID_CENT_MODES}, got {cent_mode!r}"
            )
        if cent_reg_weight < 0.0:
            raise ValueError(
                f"cent_reg_weight must be >= 0.0, got {cent_reg_weight!r}"
            )
        self.w_conf = float(w_conf)
        self.w_vec = float(w_vec)
        self.w_cent = float(w_cent)
        self.w_rsd = float(w_rsd)
        self.conf_from_logits = bool(conf_from_logits)
        self.cent_mode = str(cent_mode)
        self.cent_reg_weight = float(cent_reg_weight)

    def _confidence_loss_none(
        self,
        pred_confs: torch.Tensor,
        target_conf: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.conf_from_logits:
            return F.binary_cross_entropy_with_logits(
                pred_confs, target_conf, weight=weight, reduction="none"
            )
        return F.binary_cross_entropy(
            pred_confs, target_conf, weight=weight, reduction="none"
        )

    def forward(
        self,
        points: torch.Tensor,
        pred_normals: torch.Tensor,
        pred_confs: torch.Tensor,
        pred_centers: torch.Tensor,
        gt_normals_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
        gt_centers: Optional[torch.Tensor] = None,
        *,
        gt_padded: Optional[torch.Tensor] = None,
        gt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute total weighted symmetry loss in fp32.

        Supports either:
          - ``gt_normals_list``: list of B tensors ``(K_b, 6)`` or ``None`` (legacy API)
          - ``gt_padded`` ``(B, K_max, 6)`` + ``gt_mask`` ``(B, K_max)`` bool (fast dict batch)
        """
        B, N_pred, M, _ = pred_normals.shape
        dev = pred_normals.device

        if gt_centers is None:
            gt_centers = torch.zeros((B, 3), device=dev, dtype=torch.float32)

        # Force fp32 throughout the geometric loss so AMP never erodes <1° angular accuracy.
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pts = points.float()                 # (B, N_pts, 3)
            pn = pred_normals.float()            # (B, N_pred, M, 3)
            pc = pred_confs.float()              # (B, N_pred, M)
            pcent = pred_centers.float()         # (B, N_pred, 3)
            gcent = gt_centers.float()           # (B, 3)

            P_n_norm = F.normalize(pn, dim=-1, eps=1e-8)

            # Build padded GT tensor (B, K_max, 6) and per-sample counts ks
            if gt_padded is not None and gt_mask is not None:
                G_pad = gt_padded.to(device=dev, dtype=torch.float32)
                mask_bool = gt_mask.to(device=dev, dtype=torch.bool)
                ks = mask_bool.sum(dim=1).cpu().tolist()
                K_max = int(G_pad.shape[1])
            elif gt_normals_list is not None:
                ks = [
                    0 if (g is None or g.shape[0] == 0) else int(g.shape[0])
                    for g in gt_normals_list
                ]
                K_max = max(ks) if ks else 0
                G_pad = torch.zeros((B, K_max, 6), device=dev, dtype=torch.float32)
                for b, (g, k) in enumerate(zip(gt_normals_list, ks)):
                    if k > 0:
                        G_pad[b, :k] = g[:, :6].to(device=dev, dtype=torch.float32)
            else:
                raise ValueError(
                    "Provide either gt_normals_list or (gt_padded, gt_mask)."
                )

            if K_max > M:
                raise ValueError(
                    f"Got {K_max} ground-truth planes but only {M} prediction heads. "
                    "Increase amount_of_plane_normals_predicted or filter the labels."
                )

            # All shapes in the batch have K == 0 (e.g. pure revolution solids)
            if K_max == 0:
                zeros_target = torch.zeros_like(pc)
                loss_conf = self._confidence_loss_none(pc, zeros_target).mean()
                return self.w_conf * loss_conf

            G_n_norm = F.normalize(G_pad[..., 0:3], dim=-1, eps=1e-8)  # (B, K_max, 3)
            G_p = G_pad[..., 3:6]                                      # (B, K_max, 3)

            # ============================================================
            # STEP 1: BATCHED COST MATRIX ON GPU + 1 SINGLE CPU TRANSFER
            # ============================================================
            with torch.no_grad():
                dot = torch.einsum("bnmc,bkc->bnmk", P_n_norm, G_n_norm)
                cost_angle = (1.0 - dot.abs()).mean(dim=1)  # (B, M, K_max)

                # Sign-aligned plane offset: orient P_n_norm to the same hemisphere as G_n_norm
                # so antipodal normal matches (P_n == -G_n) get zero offset penalty off-origin.
                sign_align = torch.where(dot >= 0.0, 1.0, -1.0)  # (B, N_pred, M, K_max)
                offset_pred_raw = (pcent.unsqueeze(2) * P_n_norm).sum(dim=-1)  # (B, N_pred, M)
                offset_gt = (G_p * G_n_norm).sum(dim=-1)                       # (B, K_max)
                cost_offset = (
                    sign_align * offset_pred_raw.unsqueeze(-1)
                    - offset_gt[:, None, None, :]
                ).abs().mean(dim=1)  # (B, M, K_max)

                cost_matrix = cost_angle + 0.5 * cost_offset  # (B, M, K_max)
                cost_cpu = cost_matrix.cpu().numpy()

            matched_idx = np.zeros((B, K_max), dtype=np.int64)
            target_conf_np = np.zeros((B, M), dtype=np.float32)
            weights_np = np.zeros((B, M), dtype=np.float32)
            valid_mask_np = np.zeros((B, K_max), dtype=np.float32)
            has_gt_np = np.zeros((B,), dtype=np.float32)

            h = float(M)
            for b, k in enumerate(ks):
                if k == 0:
                    weights_np[b, :] = 1.0
                    continue
                has_gt_np[b] = 1.0
                row_ind, col_ind = linear_sum_assignment(cost_cpu[b, :, :k])
                order = np.argsort(col_ind)
                m_idx = row_ind[order]
                matched_idx[b, :k] = m_idx
                valid_mask_np[b, :k] = 1.0
                target_conf_np[b, m_idx] = 1.0
                r = float(k)
                p1 = (h - r) / h
                p2 = r / h
                weights_np[b, :] = p2 / h
                weights_np[b, m_idx] = p1 / r

            # Single CPU -> GPU transfer for matching indices and masks
            matched_idx_t = torch.from_numpy(matched_idx).to(dev)
            target_conf = (
                torch.from_numpy(target_conf_np)
                .to(dev)
                .unsqueeze(1)
                .expand(B, N_pred, M)
            )
            weights = (
                torch.from_numpy(weights_np)
                .to(dev)
                .unsqueeze(1)
                .expand(B, N_pred, M)
            )
            valid_mask = torch.from_numpy(valid_mask_np).to(dev)  # (B, K_max)
            has_gt = torch.from_numpy(has_gt_np).to(dev)          # (B,)
            k_counts = valid_mask.sum(dim=1).clamp(min=1.0)       # (B,)

            # ============================================================
            # Eq (2): Confidence Loss (L_conf)
            # ============================================================
            bce = self._confidence_loss_none(pc, target_conf, weight=weights)
            loss_conf_per_b = bce.mean(dim=(1, 2))  # (B,)

            # Gather matched predicted normals: (B, N_pred, K_max, 3)
            gather_idx = matched_idx_t.view(B, 1, K_max, 1).expand(B, N_pred, K_max, 3)
            P_n_matched = torch.gather(P_n_norm, 2, gather_idx)

            # ============================================================
            # Eq (3): Vector Loss (L_vec)
            # ============================================================
            dot_matched = (P_n_matched * G_n_norm.unsqueeze(1)).sum(dim=-1)  # (B, N_pred, K_max)
            vec_err = F.relu(1.0 - dot_matched * dot_matched) * valid_mask.unsqueeze(1)
            loss_vec_per_b = (vec_err.sum(dim=(1, 2)) / (float(N_pred) * k_counts)) * has_gt

            # ============================================================
            # Eq (4): Center / Anchor Loss (L_cent)
            # ============================================================
            if self.cent_mode == "origin":
                cent_diff = pcent - gcent.unsqueeze(1)  # (B, N_pred, 3)
                loss_cent_per_b = cent_diff.abs().sum(dim=-1).mean(dim=1) * has_gt
            else:
                # Point-to-plane distance from predicted anchor to each valid GT plane
                plane_dist = (
                    (pcent.unsqueeze(2) - G_p.unsqueeze(1)) * G_n_norm.unsqueeze(1)
                ).sum(dim=-1).abs()  # (B, N_pred, K_max)
                plane_dist = plane_dist * valid_mask.unsqueeze(1)
                loss_cent_per_b = (
                    plane_dist.sum(dim=(1, 2)) / (float(N_pred) * k_counts)
                ) * has_gt
                if self.cent_reg_weight > 0.0:
                    reg_per_b = pcent.abs().mean(dim=(1, 2)) * has_gt
                    loss_cent_per_b = loss_cent_per_b + self.cent_reg_weight * reg_per_b

            # ============================================================
            # Eq (5): Reflection Symmetry Distance (L_RSD)
            # Works seamlessly for both N_pred == N_pts (dense) and N_pred == 1 (global/query)
            # ============================================================
            if self.w_rsd > 0.0:
                N_pts = pts.shape[1]
                d_true = (
                    (pts.unsqueeze(2) - G_p.unsqueeze(1)) * G_n_norm.unsqueeze(1)
                ).sum(dim=-1)  # (B, N_pts, K_max)
                P_ref_true = pts.unsqueeze(2) - 2.0 * d_true.unsqueeze(-1) * G_n_norm.unsqueeze(1)

                diff_pred = pts - pcent  # (B, N_pts, 3) via broadcast when N_pred == 1
                d_pred = (diff_pred.unsqueeze(2) * P_n_matched).sum(dim=-1)  # (B, N_pts, K_max)
                P_ref_pred = pts.unsqueeze(2) - 2.0 * d_pred.unsqueeze(-1) * P_n_matched

                rsd_err = (P_ref_pred - P_ref_true).abs() * valid_mask.view(B, 1, K_max, 1)
                loss_rsd_per_b = (
                    rsd_err.sum(dim=(1, 2, 3)) / (float(N_pts) * k_counts * 3.0)
                ) * has_gt
            else:
                loss_rsd_per_b = torch.zeros_like(loss_conf_per_b)

            total_per_b = (
                self.w_conf * loss_conf_per_b
                + self.w_vec * loss_vec_per_b
                + self.w_cent * loss_cent_per_b
                + self.w_rsd * loss_rsd_per_b
            )
            return total_per_b.mean()
