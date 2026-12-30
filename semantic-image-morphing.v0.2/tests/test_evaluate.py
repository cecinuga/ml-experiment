"""The scores on pictures whose score is known."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from stwm_utils.testing import texture

from graft.evaluate import Judge, all_ways, brightness, covered, lines_kept, partners, recoloured, seams
from graft.transfer import CutOut


def cut(picture: np.ndarray) -> CutOut:
    x = torch.from_numpy(picture).permute(2, 0, 1)[None].float() / 255
    return CutOut(x, torch.ones(1, 1, *picture.shape[:2]), (0, 0, len(picture)))


def stripes(period: float, angle: float, size: int = 128) -> np.ndarray:
    y, x = np.mgrid[:size, :size]
    wave = np.sin((x * np.cos(angle) + y * np.sin(angle)) * 2 * np.pi / period)
    return np.repeat(((wave + 1) * 100 + 20).astype(np.uint8)[..., None], 3, 2)


def test_lines_know_directions_and_not_contrast():
    everywhere = np.ones((128, 128), bool)
    a = brightness(stripes(16, 0))
    assert lines_kept(a, a, everywhere) == pytest.approx(1, abs=1e-3)
    assert lines_kept(255 - a * 0.3, a, everywhere) == pytest.approx(1, abs=1e-3)
    assert lines_kept(brightness(stripes(16, np.pi / 2)), a, everywhere) == pytest.approx(-1, abs=0.02)
    assert abs(lines_kept(brightness(stripes(16, np.pi / 4)), a, everywhere)) < 0.02
    assert lines_kept(np.full_like(a, 7), a, everywhere) == 0
    noise = [np.random.default_rng(i).normal(100, 20, (128, 128)).astype(np.float32) for i in range(2)]
    assert abs(lines_kept(*noise, everywhere)) < 0.1


def test_a_has_all_lines_and_b_is_at_no_distance_from_itself():
    a, b = stripes(24, 0.3), texture(128, 128, 3)
    judge = Judge(cut(a), cut(b))
    of_a, of_b = judge(a), judge(b)
    assert of_a["lines"] == pytest.approx(1, abs=1e-3) and abs(of_b["lines"]) < 0.5
    assert of_b["colour"] < 0.02 * of_a["colour"] and of_b["texture"] < 0.05 * of_a["texture"]


def test_texture_ignores_brightness_and_contrast():
    a, b = stripes(24, 0.3), texture(128, 128, 3)
    judge = Judge(cut(a), cut(b))
    assert judge(b // 2 + 60)["texture"] < 0.1 * judge(a)["texture"]
    assert judge(a // 2 + 60)["texture"] == pytest.approx(judge(a)["texture"], rel=0.05)


def test_covered_is_a_share_of_the_sums():
    before = np.array([10.0, 20.0, 1.0])
    assert covered(before, before) == (0, 0) and covered(before * 0, before) == (1, 0)
    share, error = covered(np.array([5.0, 10.0, 2.0]), before)      # the last pair alone would say -100%
    assert share == pytest.approx(1 - 17 / 31) and 0 < error < 0.5


def test_seams_see_the_grid_of_the_cells():
    everywhere, smooth = np.ones((64, 64), bool), brightness(texture(64, 64, 0))
    assert seams(smooth, everywhere) == pytest.approx(1, abs=0.1)
    blocks = np.kron(np.random.default_rng(0).random((16, 16)), np.ones((4, 4))).astype(np.float32) * 50
    assert seams(smooth + blocks, everywhere) > 3


def test_recoloured_takes_the_colours_and_keeps_the_lines():
    a, b = texture(128, 128, 1), texture(128, 128, 2) // 3 + 100
    judge = Judge(cut(a), cut(b))
    before, after = judge(a), judge(recoloured(cut(a), cut(b)))
    assert after["colour"] < 0.2 * before["colour"] and after["lines"] > 0.7


def test_partners_are_of_another_kind_and_used_once():
    kinds = ["car"] * 5 + ["dog"] * 4 + ["cow"] * 3
    for seed in range(20):
        order = partners(kinds, seed)
        assert sorted(order) == list(range(12)) and all(kinds[i] != kinds[j] for i, j in enumerate(order))
    with pytest.raises(ValueError, match="one kind"):
        partners(["car"] * 5 + ["dog"])


def test_all_ways_scores_every_way(features, painter):
    a, b = cut(texture(64, 64, 1)), cut(texture(64, 64, 2))
    ways, seconds = all_ways(features, {"painter x": painter}, a, b, 2, slow=False)
    assert list(ways) == ["A as it is", "recoloured", "bare patches", "painter x, keep 0", "painter x, keep 0.5",
                          "painter x, keep 1"]
    assert all(w.shape == (64, 64, 3) and w.dtype == np.uint8 for w in ways.values()) and seconds["painter"] > 0
    assert np.abs(ways["painter x, keep 1"].astype(int) - ways["bare patches"]).max() <= 1      # it is untrained
