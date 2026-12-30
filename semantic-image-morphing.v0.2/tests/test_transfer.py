"""From two photos to one: nothing outside the outline may change."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from stwm_utils.testing import texture

from graft.transfer import cut_out, join_bands, paint, paint_slowly, paste, prepare, split_bands


def disc(h: int, w: int, x: int, y: int, r: int) -> np.ndarray:
    rows, columns = np.mgrid[:h, :w]
    return (rows - y) ** 2 + (columns - x) ** 2 < r * r


@pytest.fixture
def two():
    a, b = texture(120, 160, 1), texture(100, 90, 2)
    return a, disc(120, 160, 100, 60, 35), b, disc(100, 90, 45, 50, 38)


def test_cut_out_holds_the_whole_object_in_the_middle(two):
    a, mask, *_ = two
    cut = cut_out(a, mask, 64)
    x, y, side = cut.box
    assert mask[y:y + side, x:x + side].sum() == mask.sum()
    assert abs(x + side / 2 - 100) <= 1.5 and abs(y + side / 2 - 60) <= 1.5
    assert cut.photo.shape == (1, 3, 64, 64) and 0 <= cut.photo.min() and cut.photo.max() <= 1
    assert abs(cut.mask.sum().item() * (side / 64) ** 2 - mask.sum()) < 0.03 * mask.sum()


def test_cut_out_stays_in_the_photo():
    a = texture(80, 200, 0)
    mask = np.zeros((80, 200), bool)
    mask[0:80, 0:190] = True                                # wider than the photo is high
    assert cut_out(a, mask, 32).box == (55, 0, 80)
    mask[:] = False
    mask[0:10, 190:200] = True
    x, y, side = cut_out(a, mask, 32).box
    assert (y, x + side) == (0, 200)


def test_cut_out_says_what_is_wrong(two):
    a, mask, *_ = two
    with pytest.raises(ValueError, match="empty"):
        cut_out(a, mask & False, 64)
    with pytest.raises(ValueError, match="160 x 120"):
        cut_out(a, mask[:50], 64)


def test_paste_changes_only_the_object(two):
    a, mask, *_ = two
    cut = cut_out(a, mask, 64)
    before = a.copy()
    out = paste(a, mask, torch.zeros(1, 3, 64, 64), cut.box)
    near = disc(120, 160, 100, 60, 35 + 4)
    assert np.array_equal(out[~near], a[~near]) and np.array_equal(a, before)
    assert out[disc(120, 160, 100, 60, 31)].max() <= 1


def test_the_whole_way(two, features, painter):
    a, mask_a, b, mask_b = two
    cut_a, cut_b = cut_out(a, mask_a, 64), cut_out(b, mask_b, 64)
    pair = prepare(features, cut_a, cut_b, 2)
    assert pair.chosen.shape == (1, 256) and pair.b.shape == (1, 3, 64, 128)
    y = paint(painter, pair)
    assert y.shape == (1, 3, 64, 64)
    assert torch.equal(y, pair.mosaic.clamp(0, 1))          # an untrained painter changes nothing
    colours = set(map(tuple, (pair.mosaic[0].flatten(1).T.numpy() * 255).round().astype(int).tolist()))
    of_b = set(map(tuple, (cut_b.photo[0].flatten(1).T.numpy() * 255).round().astype(int).tolist()))
    assert colours <= of_b


def test_the_slow_way_gets_nearer_and_leaves_the_background(two, features):
    a, mask_a, b, mask_b = two
    pair = prepare(features, cut_out(a, mask_a, 64), cut_out(b, mask_b, 64), 2)
    y = paint_slowly(features, pair, steps=4)
    outside = (pair.a.mask == 0).expand(-1, 3, -1, -1)
    assert torch.allclose(y[outside], pair.a.photo[outside], atol=1e-6)
    assert not torch.allclose(y, torch.lerp(pair.a.photo, pair.mosaic, pair.a.mask))
    assert torch.equal(y, paint_slowly(features, pair, steps=4))        # the same seed, the same picture


def test_bands_add_up_to_the_picture(photos):
    bands = split_bands(photos)
    assert [b.shape[-1] for b in bands] == [64, 32, 16, 8, 4]
    assert torch.allclose(join_bands(bands), photos, atol=1e-5)
