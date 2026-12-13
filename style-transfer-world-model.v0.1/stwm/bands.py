"""Multi-band transfer (v0.1's ``--bands``): which blur sigmas make the bands, and the blur itself.

Blur the frames at increasing sigmas s_1 < ... < s_K and encode each version, L_k = enc(blur_{s_k} x).
Band k is L_k - L_{k+1}, the latent detail that disappears between those two blurs; the last band is
L_K, the coarse base. Every band gets its own map, fitted on that band of the clip and of the style
image, and the moved bands are summed before the decoder. The bands add up to enc(x) (the sum
telescopes), so alpha = 0 is still the input, and each map is still one affine function for the whole
clip, so the coherence argument of the single map holds band by band.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def band_sigmas(bands: list[float] | tuple[float, ...] | None) -> tuple[float, ...]:
    """Blur sigmas (pixels, any order) -> ascending tuple, one band each. None -> (0.0,): one band, the whole latent."""
    if bands is None:
        return (0.0,)
    sigmas = tuple(sorted(float(s) for s in bands))
    if not sigmas:
        raise ValueError("bands: give at least one blur sigma, e.g. 0 2 8")
    if sigmas[0] < 0 or not all(math.isfinite(s) for s in sigmas):
        raise ValueError(f"bands: blur sigmas must be finite and >= 0, got {list(bands)}")
    if len(set(sigmas)) < len(sigmas):
        raise ValueError(f"bands: each blur sigma can appear only once, got {list(bands)}")
    return sigmas


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of images (..., H, W), sigma in pixels; sigma 0 returns x itself.

    The kernel reaches 3 sigma. Borders are mirrored, or repeated where the kernel is wider
    than the image (mirroring needs the image to be wider than the kernel's radius).
    """
    if sigma <= 0:
        return x
    r = max(1, math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    h, w = x.shape[-2:]
    y = x.reshape(-1, 1, h, w)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect" if r < w else "replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect" if r < h else "replicate"), k.view(1, 1, -1, 1))
    return y.reshape(x.shape)


