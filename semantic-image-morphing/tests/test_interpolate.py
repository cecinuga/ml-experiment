"""The two paths between codes: ends, lengths, speed, and the cases where the formula divides by zero."""

from __future__ import annotations

import math

import pytest
import torch

from morphing.interpolate import PATHS, lerp, morph, slerp

ALPHAS = torch.linspace(0, 1, 11)


@pytest.fixture
def codes():
    torch.manual_seed(0)
    return torch.randn(1, 128), 1.7 * torch.randn(1, 128)


@pytest.mark.parametrize("path", PATHS.values(), ids=PATHS)
def test_ends_are_the_codes(path, codes):
    z = path(*codes, ALPHAS)
    assert z.shape == (11, 128)
    assert torch.allclose(z[0], codes[0][0], atol=1e-6) and torch.allclose(z[-1], codes[1][0], atol=1e-6)


@pytest.mark.parametrize("path", PATHS.values(), ids=PATHS)
def test_way_back_is_the_same_way(path, codes):
    assert torch.allclose(path(*codes, ALPHAS), path(*codes[::-1], 1 - ALPHAS), atol=1e-5)


def test_slerp_is_the_formula_of_the_specification(codes):
    z_a, z_b = (z.double() for z in codes)
    omega = math.acos(float((z_a * z_b).sum() / (z_a.norm() * z_b.norm())))
    expected = math.sin(0.7 * omega) / math.sin(omega) * z_a + math.sin(0.3 * omega) / math.sin(omega) * z_b
    assert torch.allclose(slerp(z_a, z_b, torch.tensor([0.3], dtype=torch.float64)), expected, rtol=1e-9)


def test_slerp_stays_on_the_sphere_at_a_constant_speed(codes):
    u, v = (z / z.norm() for z in codes)
    z = slerp(u, v, ALPHAS)
    assert torch.allclose(z.norm(dim=1), torch.ones(11), atol=1e-6)
    steps = (z[1:] - z[:-1]).norm(dim=1)
    assert torch.allclose(steps, steps[:1].expand(10), rtol=1e-4)


def test_the_straight_line_cuts_through_the_sphere():
    """At right angles, the usual case in many dimensions, its middle has 71% of the length."""
    a, b = torch.eye(128)[:2]
    middle = torch.tensor(0.5)
    assert lerp(a, b, middle).norm().item() == pytest.approx(1 / math.sqrt(2))
    assert slerp(a, b, middle).norm().item() == pytest.approx(1)


def test_parallel_and_opposite_codes_stay_finite():
    a = torch.randn(1, 16, generator=torch.Generator().manual_seed(0))
    for b in (a, 2 * a, -a, torch.zeros(1, 16)):
        assert torch.isfinite(slerp(a, b, ALPHAS)).all()
    assert torch.allclose(slerp(a, 2 * a, ALPHAS), lerp(a, 2 * a, ALPHAS))


def test_tiny_angles_are_not_lost():
    """1e-3 rad: arccos in float32 gets it wrong by several percent, atan2 does not."""
    a, b = torch.tensor([[1.0, 0.0]]), torch.tensor([[math.cos(1e-3), math.sin(1e-3)]])
    z = slerp(a, b, torch.tensor([0.25]))
    assert z[0, 1].item() == pytest.approx(math.sin(0.25e-3), rel=1e-5)


def test_many_pairs_at_once_are_the_pairs_one_by_one():
    torch.manual_seed(0)
    z_a, z_b = torch.randn(5, 16), torch.randn(5, 16)
    together = slerp(z_a, z_b, torch.tensor(0.4))
    alone = torch.cat([slerp(z_a[[i]], z_b[[i]], torch.tensor([0.4])) for i in range(5)])
    assert torch.allclose(together, alone, atol=1e-6)


def test_morph_ends_are_the_reconstructions(net):
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    frames = morph(net, *x, 7)
    assert frames.shape == (7, 3, 32, 32)
    assert torch.allclose(frames[[0, -1]], net.decode(net.encode(x)[0]), atol=1e-5)
