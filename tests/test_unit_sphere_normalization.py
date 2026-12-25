"""Unit-sphere normalization: values, exact inverse and per-shape cache."""

from __future__ import annotations

import pytest
import torch

from src.dataset.transforms.UnitSphereNormalization import UnitSphereNormalization

CLOUDS = {0: ([3.0, -5.0, 10.0], 2.0, 5000), 1: ([-7.0, 4.0, -2.0], 5.0, 7000)}


def make_cloud(idx: int) -> torch.Tensor:
    center, scale, n = CLOUDS[idx]
    g = torch.Generator().manual_seed(idx + 1)
    return torch.randn((n, 3), generator=g) * scale + torch.tensor(center)


def make_syms(idx: int, n: int = 5) -> torch.Tensor:
    """Planes as [normal, point, confidence], each with its own point."""
    g = torch.Generator().manual_seed(idx + 10)
    normals = torch.nn.functional.normalize(torch.randn((n, 3), generator=g), dim=-1)
    points = torch.tensor(CLOUDS[idx][0]) + torch.randn((n, 3), generator=g)
    return torch.cat([normals, points, torch.rand((n, 1), generator=g)], dim=1)


def normalize_both(tr: UnitSphereNormalization):
    return {i: tr.transform(i, make_cloud(i), make_syms(i), None, None)[1:3] for i in CLOUDS}


def test_points_end_centered_with_radius_one():
    for points, _ in normalize_both(UnitSphereNormalization()).values():
        assert torch.allclose(points.mean(0), torch.zeros(3), atol=1e-5)
        assert points.norm(dim=1).max().item() == pytest.approx(1.0, abs=1e-5)


def test_planes_move_with_the_points():
    for i, (points, syms) in normalize_both(UnitSphereNormalization()).items():
        raw_points, raw = make_cloud(i), make_syms(i)
        assert torch.equal(syms[:, :3], raw[:, :3]), "normals must not change"
        assert torch.equal(syms[:, 6], raw[:, 6])
        radius = (raw_points - raw_points.mean(0)).norm(dim=1).max()
        # Signed distance from every point to every plane, only rescaled.
        before = raw_points @ raw[:, :3].T - (raw[:, 3:6] * raw[:, :3]).sum(1)
        after = points @ syms[:, :3].T - (syms[:, 3:6] * syms[:, :3]).sum(1)
        assert torch.allclose(after, before / radius, atol=1e-5)


def test_inverse_recovers_each_shape_with_its_own_stats():
    tr = UnitSphereNormalization()
    normalized = normalize_both(tr)
    for i, (points, syms) in normalized.items():
        _, points_back, syms_back, _, _ = tr.inverse_transform(i, points, syms, None, None)
        assert torch.allclose(points_back, make_cloud(i), atol=1e-4)
        assert torch.allclose(syms_back, make_syms(i), atol=1e-4)


@pytest.mark.parametrize("keep_cache", [False, True])
def test_cache_is_dropped_after_inverse_unless_kept(keep_cache):
    tr = UnitSphereNormalization(keep_cache=keep_cache)
    normalized = normalize_both(tr)
    assert tr.has_stats(0) and tr.has_stats(1)
    tr.inverse_transform(0, *normalized[0], None, None)
    assert tr.has_stats(0) is keep_cache
    assert tr.has_stats(1)


def test_inverse_without_stats_raises():
    with pytest.raises(RuntimeError):
        UnitSphereNormalization().inverse_transform(2, make_cloud(0), make_syms(0), None, None)


def test_input_tensors_are_not_modified():
    points, syms = make_cloud(0), make_syms(0)
    UnitSphereNormalization().transform(0, points, syms, None, None)
    assert torch.equal(points, make_cloud(0))
    assert torch.equal(syms, make_syms(0))


def test_collapsed_cloud_stays_finite():
    points = torch.full((16, 3), 2.0)
    _, out, _, _, _ = UnitSphereNormalization().transform(0, points, None, None, None)
    assert torch.isfinite(out).all()
