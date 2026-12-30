"""Pure-PyTorch 3D point-cloud geometric primitives for N=1024 backbones.

Designed for 100% portability across heterogeneous GPU backends (RELELA, CENIA,
Colab, and local Windows evaluation) without compiling C++/CUDA extensions.
All distance computations run in FP32 to preserve <1 deg geometric accuracy under
``16-mixed`` AMP.
"""

from __future__ import annotations

import torch

VALID_SAMPLING_MODES = ("fps", "prefix", "random")


def index_points(features_bcn: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather point features ``(B, C, N)`` at indices ``(B, S)`` or ``(B, S, K)``."""
    B, C, _ = features_bcn.shape
    if idx.ndim == 2:
        S = idx.shape[1]
        idx_exp = idx.unsqueeze(1).expand(B, C, S)
        return torch.gather(features_bcn, 2, idx_exp)
    if idx.ndim == 3:
        S, K = idx.shape[1], idx.shape[2]
        idx_flat = idx.reshape(B, 1, S * K).expand(B, C, S * K)
        return torch.gather(features_bcn, 2, idx_flat).reshape(B, C, S, K)
    raise ValueError(f"idx must have 2 or 3 dims, got shape {tuple(idx.shape)}")


def pairwise_distances(
    query_bcn: torch.Tensor,
    key_bcn: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact pairwise Euclidean distances ``(B, N_q, N_k)`` computed in FP32."""
    with torch.amp.autocast(device_type=query_bcn.device.type, enabled=False):
        q = query_bcn.float().transpose(1, 2).contiguous()  # (B, N_q, C)
        k = q if key_bcn is None else key_bcn.float().transpose(1, 2).contiguous()
        return torch.cdist(q, k, p=2.0)


def knn_indices(
    features_bcn: torch.Tensor,
    k: int,
    query_bcn: torch.Tensor | None = None,
    exclude_self: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch k-NN indices ``(B, N_q, k)`` in XYZ or arbitrary feature space."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    dist = pairwise_distances(
        features_bcn if query_bcn is None else query_bcn,
        features_bcn,
    )  # (B, N_q, N_k)
    n_k = dist.shape[2]
    if exclude_self and query_bcn is None and n_k > 1:
        eye = torch.eye(n_k, device=dist.device, dtype=torch.bool).unsqueeze(0)
        dist = dist.masked_fill(eye, float("inf"))

    k_eff = min(k, n_k)
    idx = dist.topk(k=k_eff, dim=-1, largest=False, sorted=True).indices  # (B, N_q, k_eff)
    if k_eff < k:
        pad = idx[..., :1].expand(-1, -1, k - k_eff)
        idx = torch.cat([idx, pad], dim=-1)
    return idx


def ball_query(
    xyz_b3n: torch.Tensor,
    centroids_b3s: torch.Tensor,
    radius: float,
    nsample: int,
) -> torch.Tensor:
    """Pure-PyTorch ball query returning ``(B, S, nsample)`` neighbor indices."""
    if nsample < 1:
        raise ValueError(f"nsample must be >= 1, got {nsample}")
    dist = pairwise_distances(centroids_b3s, xyz_b3n)  # (B, S, N)
    n_pts = dist.shape[2]
    k_eff = min(nsample, n_pts)

    topk_dist, topk_idx = dist.topk(k=k_eff, dim=-1, largest=False, sorted=True)
    if k_eff < nsample:
        pad_dist = topk_dist[..., :1].expand(-1, -1, nsample - k_eff)
        pad_idx = topk_idx[..., :1].expand(-1, -1, nsample - k_eff)
        topk_dist = torch.cat([topk_dist, pad_dist], dim=-1)
        topk_idx = torch.cat([topk_idx, pad_idx], dim=-1)

    outside = topk_dist > float(radius)
    first_idx = topk_idx[..., :1].expand_as(topk_idx)
    return torch.where(outside, first_idx, topk_idx)


def farthest_point_sample(
    xyz_b3n: torch.Tensor,
    npoint: int,
    deterministic: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch greedy Farthest Point Sampling returning ``(B, npoint)`` indices."""
    B, _, N = xyz_b3n.shape
    device = xyz_b3n.device
    if npoint >= N:
        return torch.arange(N, device=device, dtype=torch.long).unsqueeze(0).expand(B, N)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        xyz = xyz_b3n.float().transpose(1, 2).contiguous()  # (B, N, 3)
        centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
        distance = torch.full((B, N), 1e10, dtype=torch.float32, device=device)
        if deterministic:
            # Start from the point farthest from the centroid for strict permutation invariance
            center = xyz.mean(dim=1, keepdim=True)
            farthest = ((xyz - center) ** 2).sum(dim=-1).argmax(dim=-1)
        else:
            farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
        batch_indices = torch.arange(B, dtype=torch.long, device=device)

        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[batch_indices, farthest, :].unsqueeze(1)  # (B, 1, 3)
            dist = ((xyz - centroid) ** 2).sum(dim=-1)  # (B, N)
            distance = torch.minimum(distance, dist)
            farthest = distance.argmax(dim=-1)
        return centroids


def subsample_points(
    xyz_b3n: torch.Tensor,
    npoint: int,
    mode: str = "fps",
) -> torch.Tensor:
    """Return ``(B, npoint)`` subsampling indices under ``fps``, ``prefix``, or ``random``."""
    if mode not in VALID_SAMPLING_MODES:
        raise ValueError(f"sampling_mode must be one of {VALID_SAMPLING_MODES}, got {mode!r}")
    B, _, N = xyz_b3n.shape
    device = xyz_b3n.device
    n_eff = min(npoint, N)

    if mode == "prefix":
        return torch.arange(n_eff, device=device, dtype=torch.long).unsqueeze(0).expand(B, n_eff)
    if mode == "random":
        if n_eff == N:
            return torch.arange(N, device=device, dtype=torch.long).unsqueeze(0).expand(B, N)
        noise = torch.rand(B, N, device=device)
        return noise.topk(k=n_eff, dim=-1, largest=False).indices
    return farthest_point_sample(xyz_b3n, n_eff, deterministic=True)
