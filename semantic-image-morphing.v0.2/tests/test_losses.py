"""Each loss is 0 for its perfect answer and larger for a wrong one."""

from __future__ import annotations

import torch

from graft import losses


def test_every_loss_is_0_for_the_same_photo(features, photos):
    maps, chosen = features(photos), torch.arange(256).expand(2, -1)
    assert losses.copied(maps, maps, chosen) < 1e-4
    assert losses.colours(photos, photos) == 0
    assert losses.shape(maps, maps).max() < 1e-5
    assert losses.same_photo(photos, maps, photos, maps) < 1e-4


def test_textures_ask_for_every_patch_of_b(features, photos):
    """A flat picture that repeats one patch of B is near B in one direction only, so it must not get away with it."""
    maps = features(photos)
    one_patch = {n: m[:, :, 2:3, 2:3].expand_as(m).contiguous() for n, m in maps.items()}
    assert losses.textures(maps, maps) < 0.05 * len(losses.TEXTURES)
    assert losses.textures(one_patch, maps) > 2 * losses.textures(maps, maps)
    assert torch.isclose(losses.textures(one_patch, maps), losses.textures(maps, one_patch), rtol=0.3)


def test_shape_ignores_a_change_of_material_and_sees_a_change_of_layout():
    """Two regions with other features in the same places: no loss. The same features in other places: a loss."""
    torch.manual_seed(0)
    left = torch.zeros(1, 1, 16, 16)
    left[..., :8] = 1
    p, q, r, s = torch.eye(8)[:4, None, :, None, None]
    a, repainted = left * p + (1 - left) * q, left * r + (1 - left) * s
    moved = a.transpose(2, 3)
    assert losses.shape({"relu4_3": repainted}, {"relu4_3": a}).item() < 1e-6
    assert losses.shape({"relu4_3": moved}, {"relu4_3": a}).item() > 0.3


def test_colours_measure_mean_and_spread(photos):
    y = photos[:1]
    assert torch.isclose(losses.colours(y + 0.1, y), torch.tensor(0.3), atol=1e-4)
    assert losses.colours((y - y.mean((2, 3), keepdim=True)) * 2 + y.mean((2, 3), keepdim=True), y) > 0.01


def test_gradients_reach_the_picture(features, photos):
    y = photos.clone().requires_grad_()
    maps_y, maps = features(y), features(photos.flip(0))
    chosen = torch.arange(256).expand(2, -1)
    (losses.copied(maps_y, maps, chosen) + losses.textures(maps_y, maps) + losses.colours(y, photos.flip(0))
     + losses.shape(maps_y, maps).mean()).backward()
    assert y.grad.isfinite().all() and y.grad.abs().sum() > 0
