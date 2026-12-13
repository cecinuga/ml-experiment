"""v0.1's inference speed-ups change no result beyond float rounding: encoder batch size, and the latent
cache that skips the second encoding pass (with and without bands)."""

import numpy as np
import pytest
import torch

from stwm.pipeline import STWM, latent_cache_mb
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import LatentStats, build_encoder


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    enc = build_encoder("convnextv2", variant="convnextv2_atto.fcmae", pretrained=False)
    c = enc.info.channels
    dec = CausalDecoder(c, widths=(32, 16, 16, 8), blocks=(1, 1, 1, 0))
    with torch.no_grad():
        dec.head[1].weight.normal_(0, 0.1)  # the zero-initialised head would make every output flat grey
    return STWM(enc, LatentStats(c), dec)


def clip(seed, t=5, h=48, w=64):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (t, h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("bands", [None, [0, 2], [1, 4]])
def test_latent_cache_gives_the_same_output_as_encoding_twice(model, bands):
    frames, style = clip(0), clip(1, t=1)[0]
    once = model.stylize(frames, style, alpha=0.7, bands=bands, cache_mb=1e9)
    twice = model.stylize(frames, style, alpha=0.7, bands=bands, cache_mb=0)
    assert once.info["latents_cached"] and not twice.info["latents_cached"]
    diff = np.abs(once.decoded.astype(int) - twice.decoded.astype(int))
    assert diff.max() <= 2 and diff.mean() < 0.1  # float16 storage of the latents: rounding only


def test_encoder_batch_size_does_not_change_the_output(model):
    frames, style = clip(2), clip(3, t=1)[0]
    a = model.stylize(frames, style, alpha=0.5, chunk=1, cache_mb=0).decoded.astype(int)
    b = model.stylize(frames, style, alpha=0.5, chunk=4, cache_mb=0).decoded.astype(int)
    assert np.abs(a - b).max() <= 1


def test_latent_cache_size():
    # 480p, 192 channels at 1/8: 60 x 106 positions, float16 -> about 2.33 MB per frame and map
    assert latent_cache_mb(1, 480, 848, 192, 8, (0.0,)) == pytest.approx(60 * 106 * 192 * 2 / 2**20)
    assert latent_cache_mb(10, 480, 848, 192, 8, (0.0, 2.0)) == pytest.approx(20 * 60 * 106 * 192 * 2 / 2**20)
    assert latent_cache_mb(10, 480, 848, 192, 8, (1.0, 4.0)) == pytest.approx(30 * 60 * 106 * 192 * 2 / 2**20)
