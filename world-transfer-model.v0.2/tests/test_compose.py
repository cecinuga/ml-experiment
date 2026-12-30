"""Position and size are guaranteed by geometry: these tests are that guarantee."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from wtm.compose import (Placement, cut_windows, extent, far_to_near, fill_holes, fit_frame, ground_plan, lay, outline,
                         windows)

STILL = torch.tensor([False]), torch.tensor([0.0])


def box_mask(left: int, top: int, right: int, bottom: int, k: int = 32) -> torch.Tensor:
    m = torch.zeros(1, 1, k, k)
    m[..., top:bottom, left:right] = 1
    return m


def test_a_canvas_laid_on_its_own_frame_is_the_scene_again():
    scene = torch.rand(1, 2, 32, 32, generator=torch.Generator().manual_seed(0))
    here = Placement(torch.tensor([[0.375, 0.625, 0.25, 0.25]]), *STILL)       # cells 4 to 20, and 12 to 28
    laid, q = lay(scene[..., 12:28, 4:20], here, torch.tensor([[4, 12]]), 16, 32)
    assert torch.allclose(laid, scene[..., 12:28, 4:20], atol=1e-5)
    assert q.abs().max() < 1


@pytest.mark.parametrize("shape", [(2, 12, 30, 20), (12, 1, 20, 31), (0, 0, 32, 32)])
@pytest.mark.parametrize("box", [(0.1, 0.5, 0.5, 0.7), (0.6, 0.2, 0.7, 0.9)])
def test_a_new_object_has_the_area_and_the_foot_of_the_old_one(shape, box):
    """A lamp that becomes a car: another outline, the same area, standing on the same spot."""
    alpha, old = box_mask(*shape), torch.tensor([box])
    p = fit_frame(alpha, *STILL, old, torch.zeros(1, 4), torch.tensor([False]))
    middle, half = outline(alpha)
    centre, side = p.frame[:, :2] + p.frame[:, 2:] * middle, p.frame[:, 2:] * half
    assert (4 * side.prod()).item() == pytest.approx((box[2] - box[0]) * (box[3] - box[1]), rel=1e-4)
    assert centre[0, 0].item() == pytest.approx((box[0] + box[2]) / 2, abs=1e-5)
    assert (centre + side)[0, 1].item() == pytest.approx(box[3], abs=1e-5)
    w, h = shape[2] - shape[0], shape[3] - shape[1]
    assert (side[0, 0] / side[0, 1]).item() == pytest.approx(w / h, rel=1e-4)      # its proportions are its own


def test_a_region_takes_the_place_it_is_given():
    frame = torch.tensor([[0.5, 0.8, 0.5, 0.2]])
    p = fit_frame(box_mask(3, 3, 9, 20), torch.tensor([True]), torch.tensor([0.3]), torch.rand(1, 4), frame,
                  torch.tensor([True]))
    assert torch.equal(p.frame, frame) and not p.mirror.item() and p.turn.item() == 0


def test_windows_hold_what_is_laid_in_them():
    g = torch.Generator().manual_seed(0)
    frame = torch.cat([torch.rand(200, 2, generator=g), 0.02 + 0.4 * torch.rand(200, 1, generator=g).expand(-1, 2)], 1)
    p = Placement(frame, torch.zeros(200, dtype=torch.bool), torch.zeros(200))
    size, origin = windows(p, 32)
    assert set(size.tolist()) == {8, 16, 24, 32}
    assert (origin >= 0).all() and (origin + size[:, None] <= 32).all()
    low, high = (frame[:, :2] - frame[:, 2:]).clamp(0, 1) * 32, (frame[:, :2] + frame[:, 2:]).clamp(0, 1) * 32
    assert (origin <= low + 1).all() and (origin + size[:, None] >= high - 1).all()


def test_cut_windows_cuts_where_it_is_told():
    maps = torch.arange(2 * 3 * 8 * 8).view(2, 3, 8, 8).float()
    out = cut_windows(maps, torch.tensor([1, 0]), torch.tensor([[2, 1], [0, 4]]), 4)
    assert torch.equal(out[0], maps[1, :, 1:5, 2:6]) and torch.equal(out[1], maps[0, :, 4:8, 0:4])


def test_fill_holes_keeps_what_is_there_and_invents_no_new_colour():
    rgba = torch.zeros(1, 4, 48, 48)
    rgba[:, :3] = torch.tensor([0.9, 0.0, 0.9]).view(3, 1, 1)               # what a mask hides must not leak out
    rgba[:, :3, 10:30, 10:30] = torch.tensor([0.2, 0.6, 0.3]).view(3, 1, 1)
    rgba[:, 3, 10:30, 10:30] = 1
    out = fill_holes(rgba)
    assert torch.allclose(out, torch.tensor([0.2, 0.6, 0.3]).view(1, 3, 1, 1).expand_as(out), atol=1e-4)


def test_the_ground_covers_the_scene_once_and_goes_on_behind_objects():
    labels = np.ones((64, 64), np.uint8)
    labels[32:] = 2
    labels[40:60, 10:30] = 3                                                # an object that stands on region 2
    labels[:4, :4] = 0                                                      # and pixels nobody labelled
    plan = ground_plan(labels, [1, 2], 8)
    assert np.allclose(plan.sum(0), 1)
    assert plan[1, 5:7, 2:3].min() == 1 and plan[0, 0, 0] == 1
    with pytest.raises(ValueError, match="no region"):
        ground_plan(labels, [], 8)


def test_what_stands_lower_in_the_picture_is_nearer():
    box = torch.tensor([[0, 0, 1, 0.9], [0, 0, 1, 0.3], [0, 0, 1, 0.6]])
    assert far_to_near(box).tolist() == [1, 2, 0]


def test_extent_is_the_box_of_a_map():
    plan = np.zeros((2, 8, 8), np.float32)
    plan[0, 2:4, 1:8] = 0.5
    assert extent(plan).tolist() == [[1 / 8, 2 / 8, 1, 4 / 8], [1, 1, 0, 0]]
