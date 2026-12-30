"""The rulers: on inputs whose score is known, and once over the drawn dataset."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from wtm import evaluate as ev
from wtm.pipeline import Options


def test_jobs_cover_what_they_should():
    assert ev.jobs(["car", "boat", "teapot"]).tolist() == [list(ev.JOBS).index("vehicle")] * 2 + [-1]
    names = [n for group in ev.JOBS.values() for n in group.split(", ")]
    assert len(names) == len(set(names))


def test_paired_gain_finds_a_planted_gap():
    rng = np.random.default_rng(0)
    b = (rng.random((400, 3)) < 0.4).astype(float)
    a = np.where(rng.random((400, 3)) < 0.2, 1.0, b)
    b[::7, 1] = a[::7, 1] = np.nan
    gain, low, high = ev.paired_gain(a, b, torch.arange(400) // 4)
    assert gain == pytest.approx(0.6 * 0.2, abs=0.03) and low < gain < high and low > 0


def test_visible_is_what_no_nearer_object_hides():
    shapes = torch.zeros(3, 8, 8)
    shapes[0, :, :5], shapes[2, :, 3:] = 1, 1
    seen = ev.visible(shapes, order=torch.tensor([0, 2]))           # 2 is nearer; 1 is a region and not asked for
    assert seen[2].sum() == 40 and seen[0].sum() == 24 and seen[1].sum() == 0


def test_pair_mean_needs_two_known_things():
    table = torch.tensor([[0.0, 0.5], [0.5, 1.0]])
    assert ev.pair_mean([0, 1, 1], table) == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert math.isnan(ev.pair_mean([0, -1], table))


def test_an_untrained_network_rebuilds_like_paste(net, autoencoder, val_photos):
    """It changes nothing, so whole cut-outs come back as they went in, but without their light."""
    scenes = ev.full_scenes(val_photos)
    assert len(scenes) == len(val_photos.world)
    got = ev.rebuild(net, autoencoder, val_photos, scenes[:3], damage=0)
    assert got["paste/objects"] < 0.06 and got["paste/regions"] < 0.06
    assert got["network/objects"] > got["paste/objects"]
    assert ev.rebuild(net, autoencoder, val_photos, scenes[:3], damage=1)["paste/objects"] > got["paste/objects"]


def test_what_is_pasted_obeys_and_the_untrained_network_does_not(net, autoencoder, val_photos, worlds):
    got = ev.obey(net, autoencoder, val_photos, [0, 4], net.purpose(val_photos.entities), worlds, Options())
    assert got["level"] > 0.1 and 0 <= got["pose"] < 0.5 and got["redrawn"] < 0.01


def test_joint_selection_is_scored(net, val_photos, photos, worlds):
    purpose = net.purpose(val_photos.entities)
    scenes = list(range(len(val_photos.world)))
    got = ev.selection(val_photos, purpose, worlds, photos, Options(), scenes)
    assert got["recovered"] > 0.5 and -1 <= got["together"] <= 1
    assert ev.exactness(val_photos, purpose, worlds, Options(k=3, beam=10_000), scenes) == 1


def test_giveaways_are_taken_out_of_the_captions(val_photos, worlds):
    got = ev.prompts(val_photos, worlds, {"city": ["street"], "beach": ["ocean"]})
    assert got["caption"] == 1 and got["caption without its giveaway"] == 1     # "cars" and "boats" are still there
    everything = {"city": ["street", "cars", "on", "a", "busy"], "beach": ["boats", "near", "the", "sandy", "ocean"]}
    assert ev.prompts(val_photos, worlds, everything)["caption without its giveaway"] == 0
