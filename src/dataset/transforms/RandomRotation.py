from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from src.dataset.transforms.AbstractTransform import AbstractTransform


class RandomRotation(AbstractTransform):
    """Apply a Haar-uniform random 3D rotation in SO(3) to points and symmetry planes.

    Pure PyTorch implementation (normalized Gaussian quaternion -> 3x3 rotation matrix):
    stateless, fast, and automatically seeded per DataLoader worker without SciPy overhead.
    """

    def __init__(self) -> None:
        pass

    def _get_random_rotation_matrix(self, device: torch.device) -> torch.Tensor:
        q = torch.randn(4, device=device, dtype=torch.float32)
        q = F.normalize(q, dim=0, eps=1e-8)
        w, x, y, z = q.unbind(0)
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
            ]
        ).reshape(3, 3)

    @staticmethod
    def _rotate_points(points: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        return points @ R.T

    @staticmethod
    def _rotate_syms(syms: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        if syms.numel() == 0:
            return syms
        assert syms.shape[1] >= 6, (
            "Symmetry tensor must have at least 6 columns (3 normal, 3 anchor point)"
        )
        syms_rotated = syms.clone()
        syms_rotated[:, 0:3] = syms[:, 0:3] @ R.T
        syms_rotated[:, 3:6] = syms[:, 3:6] @ R.T
        return syms_rotated

    def transform(
        self,
        idx: int,
        points: torch.Tensor,
        planar_symmetries: Optional[torch.Tensor],
        axis_continue_symmetries: Optional[torch.Tensor],
        axis_discrete_symmetries: Optional[torch.Tensor],
    ) -> Tuple[
        int,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        R = self._get_random_rotation_matrix(points.device)
        points = self._rotate_points(points, R)

        if planar_symmetries is not None:
            planar_symmetries = self._rotate_syms(planar_symmetries, R)
        if axis_continue_symmetries is not None:
            axis_continue_symmetries = self._rotate_syms(axis_continue_symmetries, R)
        if axis_discrete_symmetries is not None:
            axis_discrete_symmetries = self._rotate_syms(axis_discrete_symmetries, R)

        return (
            idx,
            points,
            planar_symmetries,
            axis_continue_symmetries,
            axis_discrete_symmetries,
        )

    def inverse_transform(self, *args, **kwargs):
        raise NotImplementedError("RandomRotation is stateless and has no inverse_transform.")

    def has_stats(self, idx: int) -> bool:
        return False

    def clear_cache(self) -> None:
        pass
