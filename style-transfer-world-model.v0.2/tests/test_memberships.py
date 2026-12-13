"""Soft memberships: the walk keeps strong edges sharp, time averaging along flow, guided upsampling."""

import numpy as np

from stwm.memberships import carry, feature_distances, full_resolution, guided_filter, smooth_in_time, walk


def test_walk_is_a_distribution_and_respects_strong_edges():
    h, w = 6, 10
    lab = np.zeros((h, w), int)
    lab[:, 5:] = 1
    z = np.zeros((4, h, w))
    weak = walk(lab, 2, feature_distances(z) + 1.0, 6)
    z[:, :, 5:] = 5.0                                        # a strong edge where the labels change
    strong = walk(lab, 2, feature_distances(z) + 1e-3, 6)
    assert np.allclose(weak.sum(0), 1) and np.allclose(strong.sum(0), 1)
    assert np.array_equal(walk(lab, 2, feature_distances(z), 0)[1], (lab == 1).astype(np.float32))
    # next to the edge the strong-edge walk stays much more certain
    assert strong[0, :, 4].mean() > weak[0, :, 4].mean() + 0.2


def test_carry_and_time_average():
    prev = np.random.default_rng(0).random((3, 5, 7)).astype(np.float32)
    assert np.allclose(carry(prev, np.zeros((5, 7, 2), np.float32)), prev)
    shifted = carry(prev, np.dstack([np.zeros((5, 7)), np.ones((5, 7))]).astype(np.float32))
    assert np.allclose(shifted[:, :, :-1], prev[:, :, 1:])
    cur = np.zeros_like(prev)
    cur[0] = 1
    out = smooth_in_time(cur, prev / prev.sum(0), np.zeros((5, 7, 2), np.float32), 0.5)
    assert np.allclose(out.sum(0), 1) and np.array_equal(smooth_in_time(cur, None, None, 0.5), cur)


def test_guided_filter_and_full_resolution():
    rng = np.random.default_rng(1)
    guide = rng.random((40, 50)).astype(np.float32)
    assert np.allclose(guided_filter(guide, np.full((40, 50, 2), 0.3, np.float32), 4, 1e-3), 0.3, atol=1e-4)
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[:, 30:] = 255                                      # an edge at x = 30, not on the 8 px grid
    mem = np.zeros((2, 6, 8), np.float32)
    mem[0, :, :4], mem[1, :, 4:] = 1, 1                      # the grid puts the edge at x = 32
    full = full_resolution(mem, frame, radius=6, eps=1e-4)
    assert full.shape == (48, 64, 2) and np.allclose(full.sum(-1), 1, atol=1e-5)
    assert full[:, 29, 0].mean() > 0.6 and full[:, 31, 1].mean() > 0.6   # snapped to the frame's own edge
