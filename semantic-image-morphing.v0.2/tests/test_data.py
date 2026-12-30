"""The training examples: what is the same in them and what differs."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from stwm_utils.testing import texture

from graft.config import DataCfg
from graft.data import Views, crop, draw_dataset, wrong_colours


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("drawn")
    draw_dataset(root)
    return DataCfg(root=str(root), size=32)


def test_an_example_is_three_pictures_and_a_is_truth_in_other_colours(cfg):
    torch.manual_seed(0)
    a, b, truth = Views(cfg, "train")[3]
    for x in (a, b, truth):
        assert x.shape == (3, 32, 32) and x.dtype == torch.float32 and 0 <= x.min() and x.max() <= 1
    assert (a - truth).abs().mean() > 0.05 and (b - truth).abs().mean() > 0.02


def test_the_seed_of_torch_decides_the_crops(cfg):
    views = Views(cfg, "val")
    torch.manual_seed(5)
    first = views[0]
    torch.manual_seed(5)
    again, other = views[0], views[0]
    assert all(torch.equal(x, y) for x, y in zip(first, again))
    assert not torch.equal(first[2], other[2])


def test_wrong_colours_leave_every_place_where_it_is():
    """Two pixels of one colour still share a colour, and the range stays [0, 1]."""
    x = np.zeros((8, 8, 3), np.float32)
    x[:, 4:] = 0.2, 0.5, 0.9
    out = wrong_colours(x, np.random.default_rng(1))
    assert np.ptp(out[:, :4], axis=(0, 1)).max() == 0 and np.ptp(out[:, 4:], axis=(0, 1)).max() == 0
    assert out.min() >= 0 and out.max() <= 1 and np.abs(out[0, 0] - out[0, 7]).max() > 0.05


def test_a_crop_without_any_freedom_is_the_photo_or_its_mirror_image():
    photo = texture(64, 64, 0)
    out = crop(photo, DataCfg(size=64, zoom=1.0, turn=0.0), np.random.default_rng(0))
    distance = min(np.abs(out - p / 255).mean() for p in (photo, photo[:, ::-1]))
    assert distance < 0.01


def test_draw_dataset_leaves_photos_alone(tmp_path):
    draw_dataset(tmp_path)
    first = sorted((tmp_path / "train").iterdir())
    kept = first[0].read_bytes()
    draw_dataset(tmp_path, seed=9)
    assert first[0].read_bytes() == kept and sorted((tmp_path / "train").iterdir()) == first


def test_an_empty_folder_says_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="get_dataset"):
        Views(DataCfg(root=str(tmp_path)), "train")
