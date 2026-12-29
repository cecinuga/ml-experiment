"""Photos, balanced epochs and augmentation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from morphing.config import DataCfg
from morphing.data import BalancedSampler, Photos, load_all, train_loader
from morphing.pictures import square, to_tensor, to_uint8, write_gif, write_picture


def cfg(root, **changes) -> DataCfg:
    return DataCfg(root=str(root), image_size=32, workers=0, **changes)


def test_photos_are_in_the_range_of_the_decoder(drawn):
    photos = Photos(drawn / "val", 32)
    x = load_all(photos)
    assert photos.domains == ["car", "dog"] and photos.domain.tolist() == [0] * 8 + [1] * 8
    assert x.shape == (16, 3, 32, 32) and x.dtype == torch.float32
    assert -1 <= x.min() < -0.5 and 0.5 < x.max() <= 1


def test_epochs_are_balanced_and_change():
    """20 cars and 5 dogs: every dog once, 5 cars, and in the next epoch other cars."""
    domain = torch.tensor([0] * 20 + [1] * 5)
    order = BalancedSampler(domain, torch.Generator().manual_seed(0))
    first, second = list(order), list(order)
    for epoch in (first, second):
        assert len(epoch) == len(order) == 10 and len(set(epoch)) == 10
        assert domain[epoch].tolist().count(1) == 5
    assert set(first) != set(second)
    assert first == list(BalancedSampler(domain, torch.Generator().manual_seed(0)))


def test_training_pictures_are_augmented_and_reproducible(drawn):
    def batches(seed, **changes):
        torch.manual_seed(seed)
        return torch.cat([x for x, _ in train_loader(cfg(drawn, **changes), 16, seed)])

    x = batches(0)
    assert x.shape == (64, 3, 32, 32) and x.min() >= -1 and x.max() <= 1
    assert torch.equal(x, batches(0)) and not torch.equal(x, batches(1))
    assert not torch.equal(x, batches(0, flip=0.0))
    jittered = batches(0, jitter=0.2)
    assert jittered.min() >= -1 and jittered.max() <= 1 and not torch.equal(x, jittered)


def test_without_augmentation_a_training_picture_is_the_photo(drawn):
    plain = train_loader(cfg(drawn, flip=0.0, crop_area=1.0), 16, 0)
    x, _ = next(iter(plain))
    photos = load_all(Photos(drawn / "train", 32))
    nearest = (x[:, None] - photos[None]).abs().amax((2, 3, 4)).amin(1)
    assert nearest.max() < 0.01                                 # one step of 8 bits is 0.008


def test_too_little_data_is_refused(drawn, tmp_path):
    with pytest.raises(ValueError, match="two folders"):
        Photos(tmp_path, 32)
    with pytest.raises(ValueError, match="fewer than one batch"):
        train_loader(cfg(drawn), 128, 0)


def test_square_keeps_the_box_and_stays_inside():
    image = np.zeros((60, 100, 3), np.uint8)
    image[20:40, 80:100] = 255                                              # touches the right edge
    assert square(image).shape == (60, 60, 3)
    cut = square(image, (80, 20, 100, 40), margin=1.5)
    assert cut.shape == (30, 30, 3) and (cut == 255).all(2).sum() == 20 * 20
    assert square(image, (0, 0, 100, 60), margin=2).shape == (60, 60, 3)     # no larger than the photo


def test_pictures_survive_the_way_in_and_out(tmp_path):
    from PIL import Image

    image = np.random.default_rng(0).integers(0, 256, (16, 16, 3), np.uint8)
    assert np.array_equal(to_uint8(to_tensor(image, 16)), image)
    write_picture(tmp_path / "a" / "x.png", image)
    assert np.array_equal(np.asarray(Image.open(tmp_path / "a" / "x.png")), image)      # red is red
    write_gif(tmp_path / "x.gif", [np.full((8, 8, 3), v, np.uint8) for v in (0, 80, 160, 240)], 1.0)
    with Image.open(tmp_path / "x.gif") as gif:
        assert gif.n_frames == 6                                            # there and back: 0 80 160 240 160 80
