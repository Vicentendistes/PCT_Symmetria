"""Preprocessing chain: farthest point sampling followed by unit-sphere normalization."""

from __future__ import annotations

import pytest
import torch

from src.dataset.transforms.ComposeTransform import ComposeTransform
from src.dataset.transforms.FarthestPointSampling import FarthestPointSampling
from src.dataset.transforms.UnitSphereNormalization import UnitSphereNormalization

N_TARGET = 256
CLOUDS = {0: ([3.0, -5.0, 10.0], 2.0, 1500), 1: ([-7.0, 4.0, -2.0], 5.0, 3000)}


def make_cloud(idx: int) -> torch.Tensor:
    center, scale, n = CLOUDS[idx]
    g = torch.Generator().manual_seed(idx + 1)
    return torch.randn((n, 3), generator=g) * scale + torch.tensor(center)


def make_syms(idx: int, n: int = 5) -> torch.Tensor:
    g = torch.Generator().manual_seed(idx + 10)
    normals = torch.nn.functional.normalize(torch.randn((n, 3), generator=g), dim=-1)
    points = torch.tensor(CLOUDS[idx][0]) + torch.randn((n, 3), generator=g)
    return torch.cat([normals, points, torch.rand((n, 1), generator=g)], dim=1)


def make_chain():
    fps = FarthestPointSampling(n_points=N_TARGET, start="centroid", keep_cache=True)
    return fps, ComposeTransform([fps, UnitSphereNormalization()])


def test_chain_samples_and_normalizes():
    _, chain = make_chain()
    for i in CLOUDS:
        _, points, _, _, _ = chain.transform(i, make_cloud(i), make_syms(i), None, None)
        assert points.shape == (N_TARGET, 3)
        # The centroid is the one of the sampled points: normalization goes last.
        assert torch.allclose(points.mean(0), torch.zeros(3), atol=1e-5)
        assert points.norm(dim=1).max().item() == pytest.approx(1.0, abs=1e-5)


def test_chain_inverse_recovers_the_sampled_points_and_planes():
    fps, chain = make_chain()
    done = {i: chain.transform(i, make_cloud(i), make_syms(i), None, None)[1:3] for i in CLOUDS}
    for i, (points, syms) in done.items():
        _, points_back, syms_back, _, _ = chain.inverse_transform(i, points, syms, None, None)
        assert torch.allclose(points_back, make_cloud(i)[fps.get_indices(i)], atol=1e-4)
        assert torch.allclose(syms_back, make_syms(i), atol=1e-4)


def test_fps_picks_distinct_and_spread_points():
    cloud = make_cloud(0)
    idxs = FarthestPointSampling(n_points=N_TARGET)._fps_indices(cloud, N_TARGET)
    assert len(set(idxs.tolist())) == N_TARGET
    # Largest hole left in the cloud: smaller than with the first 256 points.
    hole = torch.cdist(cloud, cloud[idxs]).min(1).values.max()
    assert hole < 0.8 * torch.cdist(cloud, cloud[:N_TARGET]).min(1).values.max()


def test_fps_is_deterministic_from_the_centroid():
    fps = FarthestPointSampling(n_points=N_TARGET)
    assert torch.equal(fps._fps_indices(make_cloud(1), 64), fps._fps_indices(make_cloud(1), 64))


def test_fps_keeps_small_clouds_whole():
    cloud = make_cloud(0)[:100]
    _, points, _, _, _ = FarthestPointSampling(n_points=N_TARGET).transform(0, cloud, None, None, None)
    assert sorted(map(tuple, points.tolist())) == sorted(map(tuple, cloud.tolist()))


def test_fps_indices_need_the_cache():
    fps = FarthestPointSampling(n_points=8)
    fps.transform(0, make_cloud(0), None, None, None)
    with pytest.raises(RuntimeError):
        fps.get_indices(0)
