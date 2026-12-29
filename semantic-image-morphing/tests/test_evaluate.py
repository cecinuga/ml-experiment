"""The scores have the values the README says they have for pictures whose answer is known."""

from __future__ import annotations

import math

import pytest
import torch

from morphing.evaluate import (Look, describe_codes, edge_strength, kernel_distance, largest_jump, novelty,
                               principal_components, rebuild, rebuild_linear, score_ends, score_middles)
from morphing.losses import kl_per_dimension


@pytest.fixture
def noise():
    torch.manual_seed(0)
    return torch.randn(3, 6, 3, 32, 32)


def test_a_cross_fade_has_nothing_new_and_a_third_picture_is_all_new(noise):
    a, b, other = noise
    assert novelty(0.3 * a + 0.7 * b + 0.1, [a, b]).max() < 1e-10
    assert novelty(other, [a, b]).min() > 0.98
    half = (a + other) / math.sqrt(2)
    assert torch.allclose(novelty(half, [a, b]), torch.full((6,), 0.5), atol=0.03)


def test_averaging_unrelated_pictures_keeps_71_percent_of_the_edges(noise):
    a, b, _ = noise
    ratio = edge_strength((a + b) / 2) / ((edge_strength(a) + edge_strength(b)) / 2)
    assert torch.allclose(ratio, torch.full((6,), 1 / math.sqrt(2)), atol=0.02)


def test_kernel_distance_is_zero_for_the_same_source_and_grows_with_the_shift():
    torch.manual_seed(0)
    a, b = torch.randn(400, 16), torch.randn(400, 16)
    same, near, far = (kernel_distance(a, b + shift) for shift in (0, 0.5, 1))
    assert abs(same) < 0.02 and same < near < far
    loud = torch.rand(400, 1) * 10 + 0.1                                    # loud pictures count as much as quiet ones
    assert kernel_distance(a * loud, b + 1) == pytest.approx(far, rel=1e-5)


def test_equal_steps_have_the_smallest_jump(noise):
    a, b, _ = noise
    line = torch.stack([torch.lerp(a, b, i / 9) for i in range(10)])
    assert torch.allclose(largest_jump(line), torch.full((6,), 1 / 9), atol=1e-5)
    flip = torch.stack([a] * 5 + [b] * 5)
    assert torch.allclose(largest_jump(flip), torch.ones(6))


def test_scores_of_a_network(net, noise):
    look = Look(pretrained=False)
    x_a, x_b, others = noise.clamp(-1, 1)
    scores = score_middles(net, look, x_a, x_b, others)
    assert set(scores) == {"ends", "slerp", "lerp", "cross-fade", "cross-fade, full contrast"}
    fade = scores["cross-fade"]
    assert fade["novelty"] < 1e-6 and fade["jump"] == pytest.approx(1 / 9, abs=1e-4)
    assert scores["cross-fade, full contrast"]["novelty"] < 1e-6
    ends = score_ends(rebuild(net, x_a), x_a)
    assert ends["psnr"] < 20 and 0 <= ends["sharpness"] < 1                 # it has learned nothing
    codes = describe_codes(net, x_a)
    assert codes["mean_length"] < codes["sampled_length"] and codes["shell"] == math.sqrt(6)
    assert codes["kl"] == pytest.approx(kl_per_dimension(*net.encode(x_a)).sum().item(), rel=1e-5)


def test_nothing_is_new_in_a_linear_decoder(net, noise):
    """Whatever the path: slerp only mixes in some of the picture of the origin."""
    net.decoder = torch.nn.Sequential(torch.nn.Linear(6, 3 * 32 * 32), torch.nn.Unflatten(1, (3, 32, 32)))
    x_a, x_b, others = noise.clamp(-1, 1)
    scores = score_middles(net, Look(pretrained=False), x_a, x_b, others)
    assert all(scores[name]["novelty"] < 1e-6 for name in scores if name != "ends")
    assert scores["slerp"]["sharpness"] > scores["lerp"]["sharpness"]


def test_principal_components_find_a_linear_world():
    """Pictures made of 4 patterns and their mirror images need 8 numbers and are then perfect; 2 numbers are not
    enough. The middle of two codes is the cross-fade."""
    torch.manual_seed(0)
    patterns = torch.randn(4, 3 * 16 * 16) / 30                             # small: nothing is cut off at -1 or 1
    x = (torch.randn(200, 4) @ patterns).view(200, 3, 16, 16)
    full, few = (score_ends(rebuild_linear(*principal_components(x[:150], count), x[150:]), x[150:])["psnr"]
                 for count in (8, 2))
    assert full > 60 and few < 40
    mean, basis = principal_components(x[:150], 4)
    a, b = x[150:170], x[170:190]
    middle = rebuild_linear(mean, basis, (a + b) / 2)
    assert novelty(middle, [rebuild_linear(mean, basis, a), rebuild_linear(mean, basis, b)]).max() < 1e-6
