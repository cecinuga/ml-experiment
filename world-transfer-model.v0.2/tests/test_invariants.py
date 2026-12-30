"""What is measured in closed form: light and pose have known answers on drawn inputs."""

from __future__ import annotations

import math

import pytest
import torch

from wtm.compose import turned
from wtm.light import grid, lit, scene_light, shading, to_linear, to_srgb, unlit
from wtm.pose import FACES, alignment, elongation, pose_error, pose_of, tilt

K = 64


def bar(width: float, height: float, degrees: float = 0.0) -> torch.Tensor:
    """A (1, 1, K, K) bar around the centre, turned clockwise on the screen."""
    q, t = grid(K, K, torch.zeros(1)), math.radians(degrees)
    x, y = math.cos(t) * q[0] + math.sin(t) * q[1], math.cos(t) * q[1] - math.sin(t) * q[0]
    return ((x.abs() < width) & (y.abs() < height)).float()[None, None]


def wedge() -> torch.Tensor:
    """A triangle that is heavier on its left side."""
    q = grid(K, K, torch.zeros(1))
    return ((q[0].abs() < 0.8) & (q[1] < 0.4) & (q[1] > 0.4 * q[0] - 0.2)).float()[None, None]


def test_srgb_survives_a_round_trip():
    x = torch.linspace(0, 1, 256).view(1, 1, 16, 16).expand(1, 3, -1, -1)
    assert torch.allclose(to_srgb(to_linear(x)), x, atol=1e-5)


def test_light_can_be_taken_away_and_put_back():
    albedo = 0.2 + 0.4 * torch.rand(2, 3, K, K, generator=torch.Generator().manual_seed(0))
    light = torch.tensor([[0.1, -0.2, -0.4, 0.5, -0.3], [-0.5, -0.5, -0.5, 0.0, 0.8]])
    assert torch.allclose(unlit(lit(albedo, light), light), albedo, atol=1e-3)


def test_shading_finds_the_planted_slope_whatever_the_colour():
    slope = torch.tensor([[0.0, 0.0, 0.0, 0.6, -0.4]] * 2)
    paint = torch.tensor([[0.6, 0.2, 0.2], [0.2, 0.3, 0.6]])[:, :, None, None].expand(-1, -1, K, K)
    mask = bar(0.9, 0.7).expand(2, -1, -1, -1)
    found = shading(lit(paint, slope - torch.tensor([0.5, 0.5, 0.5, 0, 0])), mask)
    assert torch.allclose(found, slope[:, 3:], atol=0.06)                       # the ridge pulls it a little to 0


def test_scene_light_follows_the_lamp_and_not_the_things():
    scene = 0.1 + 0.6 * torch.rand(1, 3, K, K, generator=torch.Generator().manual_seed(1))
    warm = to_srgb(to_linear(scene) * torch.tensor([1.0, 0.7, 0.4]).view(1, 3, 1, 1))
    assert torch.allclose((scene_light(warm) - scene_light(scene))[0], torch.tensor([1.0, 0.7, 0.4]).log(), atol=0.02)
    red_car = scene.clone()
    red_car[:, :, 40:50, 10:30] = torch.tensor([0.7, 0.1, 0.1]).view(3, 1, 1)
    assert (scene_light(red_car) - scene_light(scene)).abs().max() < 0.1        # against 0.9 for the lamp


@pytest.mark.parametrize("degrees", [-30, -10, 0, 10, 30])
def test_tilt_means_the_same_for_a_car_and_a_tree(degrees):
    car, tree = bar(0.8, 0.3, degrees), bar(0.2, 0.8, degrees)
    for outline in (car, tree):
        assert tilt(pose_of(outline)).item() == pytest.approx(math.radians(degrees), abs=0.03)


def test_a_disc_has_no_axis():
    q = grid(K, K, torch.zeros(1))
    assert elongation(pose_of(((q ** 2).sum(0) < 0.6).float()[None, None])).item() < 0.02


def test_mirroring_changes_the_side_that_is_heavier():
    pose, mirrored = pose_of(wedge()), pose_of(wedge().flip(-1))
    assert abs(pose[0, 2]) > FACES
    assert mirrored[0, 2].item() == pytest.approx(-pose[0, 2].item(), abs=1e-5)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("degrees", [-10, 0, 7])
def test_alignment_undoes_what_was_done(mirror, degrees):
    outline = wedge()
    seen = turned(outline, torch.tensor([mirror]), torch.tensor([math.radians(degrees)]))
    back = alignment(pose_of(seen), pose_of(outline))
    assert back[0].item() == mirror
    again = turned(seen, *back)
    assert (again - outline).abs().mean() < 0.02
    assert pose_error(pose_of(again), pose_of(outline)).item() < 0.01


def test_pose_error_sees_a_wrong_turn_and_a_wrong_side():
    wanted = pose_of(wedge())
    assert pose_error(pose_of(wedge().flip(-1)), wanted).item() > 0.01
    assert pose_error(pose_of(bar(0.8, 0.2, 25)), pose_of(bar(0.8, 0.2))).item() > 0.3
