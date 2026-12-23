"""The drawn benchmark and the style augmentations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sfunet import augment
from sfunet.scenes import DOMAINS, ELLIPSE, N_CLASSES, RECTANGLE, draw_batch, make_layout


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


@pytest.mark.parametrize("domain", DOMAINS)
def test_batches_are_seeded_and_well_formed(domain):
    x, sem, inst = draw_batch(domain, 8, rng())
    again = draw_batch(domain, 8, rng())
    assert all(torch.equal(a, b) for a, b in zip((x, sem, inst), again))
    assert x.shape == (8, 3, 64, 64) and x.dtype == torch.float32 and 0 <= x.min() and x.max() <= 1
    assert ((sem > 0) == (inst > 0)).all()
    for s, i in zip(sem, inst):
        assert i.unique().tolist() == list(range(int(i.max()) + 1))             # ids are 0..K without gaps
        assert all(len(s[i == k].unique()) == 1 for k in range(1, int(i.max()) + 1))     # one class per object


def test_colour_predicts_the_class_in_the_source_and_its_opposite_when_swapped():
    for domain, sign in (("source", 1), ("swapped", -1)):
        x, sem, _ = draw_batch(domain, 32, rng())
        red_minus_blue = x[:, 0] - x[:, 2]
        assert sign * red_minus_blue[sem == ELLIPSE].mean() > 0.4
        assert sign * red_minus_blue[sem == RECTANGLE].mean() < -0.4


def test_crowd_draws_more_objects():
    _, few = make_layout(rng(), size=192)
    _, many = make_layout(rng(), size=192, crowd=12)
    assert many.max() > 30 > few.max()


def test_unknown_domain_name():
    with pytest.raises(ValueError, match="lowquality"):
        draw_batch("fog", 1, rng())


def test_class_wise_style_hides_the_class_colour():
    """After it, no fixed colour rule separates the classes: the red - blue gap flips sign from draw to draw."""
    torch.manual_seed(0)
    x, sem, _ = draw_batch("source", 64, rng())
    styled = augment.class_wise_style(x, sem, N_CLASSES)
    gap = styled[:, 0] - styled[:, 2]
    per_image = torch.stack([gap[i][sem[i] == ELLIPSE].mean() for i in range(64) if (sem[i] == ELLIPSE).any()])
    assert 0.2 < (per_image > 0).float().mean() < 0.8               # it was 1.0 in the source images


@pytest.mark.parametrize("style", [augment.random_conv, augment.amplitude_mix, augment.photometric,
                                   augment.random_style])
def test_styles_keep_the_shape_and_change_the_image(style):
    torch.manual_seed(1)
    x, _, _ = draw_batch("source", 4, rng())
    y = style(x)
    assert y.shape == x.shape and y.isfinite().all() and not torch.equal(x, y)


def test_paste_unknown_adds_one_labelled_object():
    torch.manual_seed(0)
    x, sem, inst = draw_batch("source", 16, rng())
    before = sem.clone()
    _, sem2, inst2 = augment.paste_unknown(x, sem, inst, unknown_class=N_CLASSES, p=1.0)
    assert torch.equal(sem, before)                                 # the inputs are left alone
    pasted = sem2 == N_CLASSES
    assert pasted.flatten(1).any(1).float().mean() > 0.8            # a few blobs fall mostly outside
    assert torch.equal(sem2[~pasted], sem[~pasted])
    for i in range(16):
        if pasted[i].any():
            assert inst2[i][pasted[i]].unique().tolist() == [int(inst[i].max()) + 1]
