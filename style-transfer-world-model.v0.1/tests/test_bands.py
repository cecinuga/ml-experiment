"""Multi-band transfer: the blur, the band split, and the guarantees the single-map transfer already had."""

import math

import numpy as np
import pytest
import torch

from stwm.bands import band_sigmas, gaussian_blur
from stwm.pipeline import STWM
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import LatentStats, build_encoder
from stwm_utils.transfer import ot_from_stats


def test_band_sigmas_sorts_and_checks():
    assert band_sigmas(None) == (0.0,)
    assert band_sigmas([8, 0, 2]) == (0.0, 2.0, 8.0)
    for bad in ([], [-1, 2], [2, 2], [0, math.nan]):
        with pytest.raises(ValueError):
            band_sigmas(bad)


def test_gaussian_blur():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, 40, 56, generator=g)
    assert gaussian_blur(x, 0) is x
    flat = torch.full((1, 3, 20, 20), 0.3)
    assert torch.allclose(gaussian_blur(flat, 2.5), flat, atol=1e-6)  # a weighted mean of a constant
    # a fine checkerboard is (almost) erased, a smooth ramp is (almost) kept
    yy, xx = torch.meshgrid(torch.arange(40.0), torch.arange(56.0), indexing="ij")
    checker, ramp = ((yy + xx) % 2)[None], (xx / 56)[None]
    assert gaussian_blur(checker, 2).std() < 0.01 * checker.std()
    assert torch.allclose(gaussian_blur(ramp, 2)[..., 8:-8], ramp[..., 8:-8], atol=1e-5)
    # a kernel wider than the image still works (repeated borders) and keeps the shape
    assert gaussian_blur(x[..., :8, :8], 10).shape == (2, 3, 8, 8)


def test_blur_commutes_with_shifts():
    """The new step in the coherence argument: blur a moved frame = move the blurred frame (away from borders)."""
    x = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    shift = lambda im: torch.roll(im, (3, -5), dims=(-2, -1))  # noqa: E731
    a, b = gaussian_blur(shift(x), 2.0), shift(gaussian_blur(x, 2.0))
    assert torch.allclose(a[..., 12:-12, 12:-12], b[..., 12:-12, 12:-12], atol=1e-6)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    enc = build_encoder("convnextv2", variant="convnextv2_atto.fcmae", pretrained=False)
    c = enc.info.channels
    dec = CausalDecoder(c, widths=(32, 16, 16, 8), blocks=(1, 1, 1, 0))
    return STWM(enc, LatentStats(c), dec)


def frames(seed, t=3, h=48, w=64):
    return torch.rand(t, 3, h, w, generator=torch.Generator().manual_seed(seed))


def to_uint8(x):
    return (x.clamp(0, 1) * 255 + 0.5).byte().movedim(-3, -1).numpy()


@pytest.mark.parametrize("sigmas", [(0.0,), (0.0, 2.0, 6.0), (1.5, 4.0)])
def test_bands_add_up_to_the_sharp_latent(model, sigmas):
    x = frames(2)
    bands, rest = model.split(x, sigmas)
    assert len(bands) == len(sigmas) and (rest is None) == (sigmas[0] == 0)
    total = sum(bands) + (0 if rest is None else rest)
    assert torch.allclose(total, model.encode(x), atol=1e-5)


@pytest.mark.parametrize("sigmas", [(0.0, 2.0, 6.0), (1.5, 4.0)])
def test_alpha_zero_is_the_input_and_one_band_is_the_single_map(model, sigmas):
    x, style = frames(3), frames(4, t=1)

    def fit(s):  # one map per band, from the clip's band to the style's band
        pairs = zip(model.gaussians(to_uint8(x), s), model.gaussians(to_uint8(style), s))
        return [ot_from_stats(*c.result(), *g.result()) for c, g in pairs]

    # alpha = 0: every band stays put, so the sum is the plain latent again
    assert torch.allclose(model.transport(x, fit(sigmas), sigmas, 0.0), model.encode(x), atol=1e-5)
    # one band at blur 0 is exactly the single-map transfer: the same map on the plain latent
    single = fit((0.0,))
    assert torch.equal(model.transport(x, single, (0.0,), 0.7), single[0].apply(model.encode(x).cpu(), 0.7))
    # and several bands do change the result
    assert not torch.allclose(model.transport(x, fit(sigmas), sigmas, 0.7), single[0].apply(model.encode(x), 0.7))


def test_stylize_with_bands(model):
    rng = np.random.default_rng(0)
    vid = (rng.random((4, 50, 70, 3)) * 255).astype(np.uint8)
    style = (rng.random((40, 48, 3)) * 255).astype(np.uint8)
    plain = model.stylize(vid, style, alpha=0.7)
    assert np.array_equal(model.stylize(vid, style, alpha=0.7, bands=[0]).frames, plain.frames)
    res = model.stylize(vid, style, alpha=0.7, bands=[4, 0, 1.5])
    assert res.frames.shape == plain.frames.shape == (4, 48, 64, 3)
    assert res.info["bands"] == [0.0, 1.5, 4.0] and len(res.info["band_w2"]) == 3
    assert math.isclose(res.w2_latent, math.hypot(*res.info["band_w2"]))
    assert math.isclose(plain.w2_latent, plain.info["band_w2"][0])
