from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


VALID_CENT_MODES = ("origin", "plane")

logger = logging.getLogger(__name__)

DiagnosticContext = Union[Mapping[str, Any], Callable[[], Mapping[str, Any]], None]


class NonFiniteLossInputError(ValueError):
    """NaN/Inf reached the Hungarian matching; ``report`` says which tensor and which samples.

    Subclasses ``ValueError`` (what ``linear_sum_assignment`` used to raise) so existing
    handlers keep working.
    """

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def describe_non_finite(named_tensors: Mapping[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    """Per tensor: NaN/Inf counts and the batch rows (dim 0) that contain a non-finite value.

    Only tensors that actually hold a NaN/Inf appear in the result.
    """
    report: dict[str, dict[str, Any]] = {}
    for name, t in named_tensors.items():
        if t is None or t.numel() == 0:
            continue
        t_det = t.detach()
        finite = torch.isfinite(t_det)
        if bool(finite.all()):
            continue
        n_nan = int(torch.isnan(t_det).sum())
        n_inf = int(torch.isinf(t_det).sum())
        bad_rows = (~finite).reshape(t_det.shape[0], -1).any(dim=1).nonzero().squeeze(1)
        finite_vals = t_det[finite]
        report[name] = {
            "shape": list(t_det.shape),
            "nan": n_nan,
            "inf": n_inf,
            "batch_indices": [int(i) for i in bad_rows.cpu().tolist()],
            "finite_min": float(finite_vals.min()) if finite_vals.numel() else None,
            "finite_max": float(finite_vals.max()) if finite_vals.numel() else None,
        }
    return report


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

    @staticmethod
    def _raise_non_finite(
        named_tensors: Mapping[str, torch.Tensor],
        cost_bad_samples: Sequence[int],
        diagnostic_context: DiagnosticContext,
    ) -> None:
        report = describe_non_finite(named_tensors)
        context: dict[str, Any] = {}
        try:
            raw = diagnostic_context() if callable(diagnostic_context) else diagnostic_context
            context = dict(raw or {})
        except Exception as exc:  # diagnostics must never mask the real failure
            context = {"diagnostic_context_error": repr(exc)}

        affected = sorted({i for r in report.values() for i in r["batch_indices"]} | set(cost_bad_samples))
        shape_ids = context.get("shape_ids")
        affected_ids = (
            [str(shape_ids[i]) for i in affected if i < len(shape_ids)]
            if shape_ids is not None
            else None
        )
        parts = [
            f"{name}: {r['nan']} NaN / {r['inf']} Inf of shape {r['shape']} "
            f"in batch rows {r['batch_indices']} (finite range [{r['finite_min']}, {r['finite_max']}])"
            for name, r in report.items()
        ] or ["no non-finite input tensor (cost matrix overflow)"]
        message = (
            "SymPointLoss: matrix contains invalid numeric entries (non-finite values before Hungarian "
            f"matching). Tensors: {'; '.join(parts)}. Affected batch rows: {affected}"
            + (f" (shape_ids: {affected_ids})" if affected_ids is not None else "")
            + "."
        )
        extras = {k: v for k, v in context.items() if k != "shape_ids"}
        if extras:
            message += " Context: " + ", ".join(f"{k}={v}" for k, v in extras.items()) + "."
        full_report = {
            "tensors": report,
            "cost_matrix_bad_samples": list(cost_bad_samples),
            "affected_batch_indices": affected,
            "affected_shape_ids": affected_ids,
            "context": context,
        }
        logger.error(message)
        raise NonFiniteLossInputError(message, full_report)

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
        diagnostic_context: DiagnosticContext = None,
    ) -> torch.Tensor:
        """Compute total weighted symmetry loss in fp32.

        Supports either:
          - ``gt_normals_list``: list of B tensors ``(K_b, 6)`` or ``None`` (legacy API)
          - ``gt_padded`` ``(B, K_max, 6)`` + ``gt_mask`` ``(B, K_max)`` bool (fast dict batch)

        ``diagnostic_context`` (dict, or a zero-arg callable returning one; only evaluated on
        failure) adds e.g. ``shape_ids``, ``global_step`` and ``grad_scaler_scale`` to the error
        raised when non-finite values reach the Hungarian matching.
        """
        B, N_pred, M, _ = pred_normals.shape
        dev = pred_normals.device
        # Detached per-term batch means of the last call (for logging only).
        self.last_components: dict[str, torch.Tensor] | None = None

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
                self.last_components = {"conf": loss_conf.detach()}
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

            # Non-finite cost entries would make ``linear_sum_assignment`` fail with an opaque
            # "matrix contains invalid numeric entries". Still abort, but say exactly what blew up.
            bad_samples = [
                b
                for b, k in enumerate(ks)
                if k > 0 and not np.isfinite(cost_cpu[b, :, :k]).all()
            ]
            if bad_samples:
                self._raise_non_finite(
                    {
                        "pred_normals": pn,
                        "pred_confs": pc,
                        "pred_centers": pcent,
                        "points": pts,
                        "gt_padded": G_pad,
                        "cost_matrix": cost_matrix,
                    },
                    bad_samples,
                    diagnostic_context,
                )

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

            # Unweighted terms, averaged over the batch like the total.
            self.last_components = {
                "conf": loss_conf_per_b.detach().mean(),
                "vec": loss_vec_per_b.detach().mean(),
                "cent": loss_cent_per_b.detach().mean(),
                "rsd": loss_rsd_per_b.detach().mean(),
            }
            total_per_b = (
                self.w_conf * loss_conf_per_b
                + self.w_vec * loss_vec_per_b
                + self.w_cent * loss_cent_per_b
                + self.w_rsd * loss_rsd_per_b
            )
            return total_per_b.mean()
