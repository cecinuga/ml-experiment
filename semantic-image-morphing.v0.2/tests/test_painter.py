"""What the painter may see and what it answers."""

from __future__ import annotations

import torch

from graft.features import CELL
from graft.matching import copy
from graft.painter import instance_normalised, light_and_dark


def paint(painter, features, a, b, keep):
    maps_a, maps_b = features(a), features(b)
    chosen = torch.arange(256).expand(len(a), -1)
    return painter(a, maps_a, b, maps_b, chosen, torch.full((len(a),), keep)), copy(b, chosen, (16, 16), CELL)


def test_an_untrained_painter_returns_the_patches(painter, features, photos):
    y, mosaic = paint(painter, features, photos, photos.flip(0), 0.5)
    assert torch.equal(y, mosaic)


def test_with_keep_0_the_painter_is_blind_to_a(painter, features, photos):
    torch.nn.init.normal_(painter.correct.weight, std=0.1)
    b = photos.flip(0)
    others = torch.rand(photos.shape, generator=torch.Generator().manual_seed(3))
    assert torch.equal(paint(painter, features, photos, b, 0.0)[0], paint(painter, features, others, b, 0.0)[0])
    assert not torch.equal(paint(painter, features, photos, b, 1.0)[0], paint(painter, features, others, b, 1.0)[0])


def test_light_and_dark_knows_no_colour_brightness_or_contrast(photos):
    lines = light_and_dark(photos)
    grey = photos * torch.tensor([0.299, 0.587, 0.114])[:, None, None]
    assert torch.allclose(light_and_dark(grey.sum(1, keepdim=True).expand(-1, 3, -1, -1)), lines, atol=1e-4)
    assert (light_and_dark(photos * 0.5 + 0.3) - lines).abs().mean() < 0.2 * lines.abs().mean()
    assert light_and_dark(torch.full((1, 3, 32, 32), 0.7)).abs().max() < 1e-4


def test_instance_normalised_has_mean_0_and_spread_1():
    m = instance_normalised(torch.rand(2, 3, 9, 9) * 50 + 7)
    assert m.mean((2, 3)).abs().max() < 1e-4 and (m.std((2, 3)) - 1).abs().max() < 1e-2


def test_bfloat16_changes_little(features, photos):
    from graft.painter import Painter

    torch.manual_seed(0)
    exact = Painter(16, 1)
    torch.nn.init.normal_(exact.correct.weight, std=0.1)
    half = Painter(16, 1, bfloat16=True)
    half.load_state_dict(exact.state_dict())
    y, z = (paint(p, features, photos, photos.flip(0), 1.0)[0] for p in (exact, half))
    assert z.dtype == torch.float32 and (y - z).abs().mean() < 0.02
