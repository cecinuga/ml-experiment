"""STWM v0.2 end to end on synthetic frames: one entity per side is v0.1, several entities run and report."""

import numpy as np
import pytest
import torch
from conftest import blobs_clip

from stwm.pipeline import CHUNK
from stwm_utils.colour import mkl_colour_uint8
from stwm_utils.data import crop_to_multiple, to_tensor, to_uint8
from stwm_utils.testing import texture
from stwm_utils.transfer import StreamingGaussian, ot_from_stats

MULTI = dict(entities=3, style_entities=2, min_style_cells=4, window=4, overlap=1, fine_regions=64)


@pytest.fixture(scope="module")
def clip():
    return blobs_clip(7, 64, 96), texture(80, 80, seed=4)


def v01_by_hand(model, frames, style, alpha):
    """v0.1's path written out: clip statistics, one Gaussian map, decode, global colour finish."""
    frames = crop_to_multiple(frames, model.stride)
    root = StreamingGaussian(model.E.info.channels)
    cache = []
    for i in range(0, len(frames), CHUNK):
        z = model.encode(to_tensor(frames[i:i + CHUNK])).cpu()
        root.add(z)
        cache.append(z.half())
    zs = model.encode(to_tensor(crop_to_multiple(style[None], model.stride))).cpu()
    sty = StreamingGaussian(zs.shape[1])
    sty.add(zs)
    ot = ot_from_stats(*root.result(), *sty.result(), 1e-3)
    out, state = [], None
    for z in cache:
        zm = ot.apply(z.float(), alpha)
        for t in range(len(zm)):
            x, state = model.D.step(zm[t:t + 1], state)
            out.append(to_uint8(x)[0])
    return mkl_colour_uint8(np.stack(out), style, beta=alpha)


def test_one_entity_per_side_is_v01(tiny_model, clip):
    frames, style = clip
    res = tiny_model.stylize(frames, style, alpha=0.6, entities=1, style_entities=1)
    assert np.array_equal(res.frames, v01_by_hand(tiny_model, frames, style, 0.6))
    assert res.info["entities"] == 1 and res.info["noise_gain"][0] > 0 and res.labels.max() == 0


def test_several_entities(tiny_model, clip):
    frames, style = clip
    res = tiny_model.stylize(frames, style, alpha=0.6, **MULTI)
    T, H, W = frames.shape[:3]
    assert res.frames.shape == frames.shape and res.labels.shape == (T, H // 8, W // 8)
    info = res.info
    K = info["entities"]
    assert K >= 3 and info["windows"] == 2 and sum(info["entity_cells"]) == res.labels.size
    pi = np.array(info["coupling"])
    assert pi.shape == (K, info["style_entities"]) and pi.sum() == pytest.approx(1, abs=1e-3)
    assert 0 < info["stability"] <= 1 and info["latents_cached"]
    L = res.labels                                  # the padding ring is not an entity: it copies its inner cells
    assert np.array_equal(L[:, 0, 1:-1], L[:, 1, 1:-1]) and np.array_equal(L[:, 1:-1, -1], L[:, 1:-1, -2])
    single = tiny_model.stylize(frames, style, alpha=0.6, entities=1, style_entities=1)
    assert np.abs(res.frames.astype(int) - single.frames).mean() > 0.1        # the entities change the output
    # without the cache every frame is encoded again in float32: same entities, nearly the same frames
    again = tiny_model.stylize(frames, style, alpha=0.6, cache_mb=0, **MULTI)
    assert np.array_equal(again.labels, res.labels) and not again.info["latents_cached"]
    assert np.abs(again.frames.astype(int) - res.frames).mean() < 0.5


def test_options_entity_colour_and_gain_cap(tiny_model, clip):
    frames, style = clip
    base = tiny_model.stylize(frames, style, alpha=0.8, **MULTI)
    ent = tiny_model.stylize(frames, style, alpha=0.8, colour_mode="entity", **MULTI)
    assert np.array_equal(ent.decoded, base.decoded) and not np.array_equal(ent.frames, base.frames)
    capped = tiny_model.stylize(frames, style, alpha=0.8, cov_blend=0.0, max_gain=1.2, walk_steps=0, temporal=0,
                                **MULTI)
    assert capped.info["max_gain"] == 1.2 and capped.info["settings"]["cov_blend"] == 0.0
    with pytest.raises(TypeError, match="no_such"):
        tiny_model.stylize(frames, style, no_such=1)


def test_entity_colour_with_one_entity_is_the_global_finish():
    from stwm.entity_colour import entity_colour_uint8, style_entity_means

    rng = np.random.default_rng(0)
    decoded = (rng.random((3, 32, 40, 3)) * 255).astype(np.uint8)
    style = texture(48, 48, seed=2)
    mem = np.ones((3, 1, 4, 5), np.float32)
    target = style_entity_means(style, np.zeros((6, 6), int), 8)
    out = entity_colour_uint8(decoded, decoded, style, mem, target, 0.7)
    ref = mkl_colour_uint8(decoded, style, beta=0.7)
    assert np.abs(out.astype(int) - ref).max() <= 1
