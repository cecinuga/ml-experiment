"""Finding an object: the parts that need no pretrained network, on drawn photos."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from graft.objects import find_object, largest_piece, object_in_box, refine


def overlap(a, b):
    return (a & b).sum() / (a | b).sum()


@pytest.fixture
def ball():
    """A red ball with dark spots on green noise: (photo, outline)."""
    rng = np.random.default_rng(0)
    photo = np.clip(rng.normal((60, 140, 70), 12, (160, 200, 3)), 0, 255).astype(np.uint8)
    mask = np.zeros((160, 200), np.uint8)
    cv2.circle(mask, (110, 80), 45, 1, -1)
    red = np.clip(rng.normal((200, 50, 40), 12, (160, 200, 3)), 0, 255).astype(np.uint8)
    photo[mask > 0] = red[mask > 0]
    return photo, mask > 0


def test_refine_moves_a_coarse_outline_to_the_border(ball):
    photo, truth = ball
    coarse = np.zeros_like(truth)
    coarse[45:120, 75:150] = True
    assert overlap(coarse, truth) < 0.85
    assert overlap(refine(photo, coarse), truth) > 0.95


def test_a_box_around_the_object_is_enough(ball):
    photo, truth = ball
    assert overlap(object_in_box(photo, (55, 25, 170, 135)), truth) > 0.95


def test_box_edge_cases(ball):
    photo, _ = ball
    assert object_in_box(photo, (0, 0, 200, 160)).all()
    assert object_in_box(photo, (-50, -50, 900, 900)).all()
    with pytest.raises(ValueError, match="no area"):
        object_in_box(photo, (50, 50, 50, 90))


def test_largest_piece():
    mask = np.zeros((20, 20), bool)
    mask[2:5, 2:5] = mask[10:18, 10:18] = True
    out = largest_piece(mask)
    assert out.sum() == 64 and not out[2:5, 2:5].any()
    assert not largest_piece(np.zeros((5, 5), bool)).any()


def test_find_object_even_with_random_features(features, ball):
    """Random convolutions still tell red from green, and that is all this photo asks for."""
    photo, truth = ball
    found = find_object(features, photo)
    assert found.shape == truth.shape and found.dtype == bool
    assert overlap(found, truth) > 0.9


def test_a_photo_without_any_object_is_refused_or_answered_in_its_size(features):
    flat = np.full((64, 96, 3), 128, np.uint8)
    try:
        assert find_object(features, flat).shape == (64, 96)
    except ValueError as e:
        assert "outline or a box" in str(e)
