"""STWM end to end: encode -> clip-level Gaussian transport -> causal decode -> Lab colour finish.

    frames ──E──> s_t ──standardise──> z_t ──T_alpha──> z'_t ──D (causal)──> frames' ──MKL(beta)──> output
    style  ──E──> s   ──standardise──> z (cloud) ─┘ (fits the map, once per clip)

Two passes over the video: the first accumulates the content latents' mean and
covariance, the second transports and decodes frame by frame. When the clip's latents fit
in `cache_mb` (float16, about 2.3 MB per 480p frame and band) the first pass keeps them and
the second does not encode again; a longer clip is encoded twice instead, so it never has to
sit in memory as latents.

Frames go through the encoder `chunk` at a time (2 by default). One 480p frame already keeps
a 4-core CPU busy, so bigger batches add no speed, only memory: 8 frames at a time cost about
1.1 GB more at the same speed.

With ``bands`` (multi-band transfer) the latent is first split into frequency bands by
encoding blurred copies of the frames; each band gets its own map, and the moved bands
are summed before the decoder (stwm/transfer.py explains why that keeps coherence).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import to_tensor, to_uint8
from .decoder import CausalDecoder
from .encoders import Encoder, LatentStats, build_encoder
from .transfer import GaussianOT, band_sigmas, gaussian_blur, mkl_colour_uint8, ot_from_stats

CHUNK = 2           # frames per encoder batch (see the module docstring)
CACHE_MB = 1024     # largest float16 latent cache that skips the second encoding pass


class StreamingGaussian:
    """Running mean and covariance of latent vectors, accumulated in float64."""

    def __init__(self, c: int):
        self.n = 0
        self.s1 = torch.zeros(c, dtype=torch.float64)
        self.s2 = torch.zeros(c, c, dtype=torch.float64)

    def add(self, z: torch.Tensor) -> None:
        """Count every position of latent maps (..., C, h, w) as one C-dimensional sample."""
        x = z.movedim(-3, -1).reshape(-1, z.shape[-3]).double()
        self.n += x.shape[0]
        self.s1 += x.sum(0)
        self.s2 += x.T @ x

    def result(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean (C,) and unbiased covariance (C, C), symmetrised against rounding."""
        mu = self.s1 / self.n
        S = (self.s2 - self.n * torch.outer(mu, mu)) / max(1, self.n - 1)
        return mu, (S + S.T) / 2


def latent_cache_mb(n_frames: int, height: int, width: int, channels: int, stride: int,
                    sigmas: tuple[float, ...]) -> float:
    """MB needed to keep a clip's latents in float16: one map per band, plus the finer detail if sigmas[0] > 0."""
    maps = len(sigmas) + (sigmas[0] != 0)
    return n_frames * maps * channels * (height // stride) * (width // stride) * 2 / 2**20


def crop_to_multiple(frames: np.ndarray, m: int) -> np.ndarray:
    """Centre-crop images (..., H, W, 3) so that H and W are multiples of m."""
    h, w = frames.shape[-3:-1]
    h2, w2 = h - h % m, w - w % m
    y0, x0 = (h - h2) // 2, (w - w2) // 2
    return frames[..., y0:y0 + h2, x0:x0 + w2, :]


@dataclass
class StylizeResult:
    frames: np.ndarray                  # (T, H, W, 3) uint8, the output
    decoded: np.ndarray                 # before the colour finish
    alpha: float
    colour: float
    w2_latent: float                    # distance the map covers at alpha = 1 (all bands together)
    info: dict = field(default_factory=dict)


class STWM:
    """STWM at inference: the frozen encoder, its latent statistics and the trained decoder."""

    def __init__(self, encoder: Encoder, stats: LatentStats, decoder: CausalDecoder, device: str = "cpu"):
        self.E, self.stats, self.D = encoder.to(device).eval(), stats.to(device), decoder.to(device).eval()
        self.device = device
        self.stride = encoder.info.stride

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "STWM":
        """Rebuild the model from a checkpoint of the decoder stage."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        enc = build_encoder(**ck["encoder_spec"])
        stats = LatentStats.from_state(enc.info.channels, ck["stats"])
        dec = CausalDecoder(enc.info.channels, **ck["decoder_args"])
        dec.load_state_dict(ck["decoder"])
        return cls(enc, stats, dec, device)

    @torch.no_grad()
    def encode(self, x: torch.Tensor, chunk: int = CHUNK) -> torch.Tensor:
        """(T, 3, H, W) in [0, 1] -> standardised latents (T, C, H/8, W/8)."""
        out = [self.stats.norm(self.E(x[i:i + chunk].to(self.device))) for i in range(0, x.shape[0], chunk)]
        return torch.cat(out)

    @torch.no_grad()
    def split(self, x: torch.Tensor, sigmas: tuple[float, ...] = (0.0,),
              chunk: int = CHUNK) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """Frames (T, 3, H, W) in [0, 1] -> standardised latent bands, one per blur sigma (ascending), on the CPU.

        Level k is the latent of the frames blurred at sigmas[k]. Band k is level k minus level
        k + 1, the detail the encoder loses between those two blurs; the last band is the last
        level, the coarse base. The second value is the detail finer than sigmas[0] (the sharp
        latent minus level 0), or None when sigmas[0] is 0. Bands plus that detail add up to the
        sharp latent. With sigmas = (0,) there is one band: the plain latent, as `encode` gives it.
        """
        x = x.to(self.device)
        levels = [self.encode(gaussian_blur(x, s), chunk).cpu() for s in sigmas]
        bands = [fine - coarse for fine, coarse in zip(levels, levels[1:])] + [levels[-1]]
        rest = None if sigmas[0] == 0 else self.encode(x, chunk).cpu() - levels[0]
        return bands, rest

    @torch.no_grad()
    def gaussians(self, frames: np.ndarray, sigmas: tuple[float, ...] = (0.0,),
                  chunk: int = CHUNK) -> list[StreamingGaussian]:
        """Mean and covariance of each latent band of RGB uint8 frames (T, H, W, 3), encoded `chunk` at a time."""
        accs = [StreamingGaussian(self.E.info.channels) for _ in sigmas]
        for i in range(0, len(frames), chunk):
            for acc, band in zip(accs, self.split(to_tensor(frames[i:i + chunk]), sigmas, chunk)[0]):
                acc.add(band)
        return accs

    @torch.no_grad()
    def transport(self, x: torch.Tensor, maps: list[GaussianOT], sigmas: tuple[float, ...], alpha: float,
                  chunk: int = CHUNK) -> torch.Tensor:
        """Frames (T, 3, H, W) in [0, 1] -> stylised latents: every band moved by its own map, then summed."""
        return self.move(*self.split(x, sigmas, chunk), maps, alpha)

    @staticmethod
    def move(bands: list[torch.Tensor], rest: torch.Tensor | None, maps: list[GaussianOT],
             alpha: float) -> torch.Tensor:
        """Latent bands -> each moved by its own map, summed with `rest` (the detail finer than every band, kept
        as it is; None when there is none)."""
        z = rest
        for ot, band in zip(maps, bands):
            moved = ot.apply(band, alpha)
            z = moved if z is None else z + moved
        return z

    @torch.no_grad()
    def stylize(self, frames: np.ndarray, style: np.ndarray, alpha: float = 0.6, colour: float | None = None,
                eps: float = 1e-3, chunk: int = CHUNK, bands: list[float] | None = None,
                cache_mb: float = CACHE_MB) -> StylizeResult:
        """frames: (T, H, W, 3) uint8; style: (h, w, 3) uint8. colour=None uses alpha for the colour finish.

        chunk: frames per encoder batch. cache_mb: keep the first pass's latents (float16) and skip
        the second encoding when they need at most this many MB; 0 always encodes twice.

        bands: blur sigmas in pixels (of the processed frames, and of the style image as given),
        one transport map per band, see `split`. None (the default) is one band, the whole
        latent: the single-map transfer, the same as bands=[0].
        """
        colour = alpha if colour is None else colour
        sigmas = band_sigmas(bands)
        frames = crop_to_multiple(frames, self.stride)
        need = latent_cache_mb(len(frames), *frames.shape[1:3], self.E.info.channels, self.stride, sigmas)
        cache = [] if need <= cache_mb else None
        accs = [StreamingGaussian(self.E.info.channels) for _ in sigmas]
        for i in range(0, len(frames), chunk):                                 # pass 1: content statistics
            bands_i, rest_i = self.split(to_tensor(frames[i:i + chunk]), sigmas, chunk)
            for acc, band in zip(accs, bands_i):
                acc.add(band)
            if cache is not None:                                              # ... and the latents, if they fit
                cache.append(([b.half() for b in bands_i], None if rest_i is None else rest_i.half()))
        stats_c = [g.result() for g in accs]
        stats_s = [g.result() for g in self.gaussians(crop_to_multiple(style[None], self.stride), sigmas)]
        maps = [ot_from_stats(*c, *s, eps) for c, s in zip(stats_c, stats_s)]
        out, state = [], None
        for k, i in enumerate(range(0, len(frames), chunk)):                   # pass 2: transport and decode
            if cache is not None:
                (bands_i, rest_i), cache[k] = cache[k], None                    # free each chunk once used
                z = self.move([b.float() for b in bands_i], None if rest_i is None else rest_i.float(), maps, alpha)
            else:
                z = self.transport(to_tensor(frames[i:i + chunk]), maps, sigmas, alpha, chunk)
            for t in range(z.shape[0]):
                x, state = self.D.step(z[t:t + 1].to(self.device), state)
                out.append(to_uint8(x.cpu())[0])
        decoded = np.stack(out)
        final = decoded
        if colour > 0:
            final = mkl_colour_uint8(decoded, style, beta=colour)  # chunk by chunk: memory flat in clip length
        return StylizeResult(frames=final, decoded=decoded, alpha=alpha, colour=colour,
                             w2_latent=math.hypot(*(ot.w2 for ot in maps)),
                             info={"content_points": accs[0].n, "bands": list(sigmas),
                                   "latents_cached": cache is not None, "latent_cache_mb": round(need, 1),
                                   "band_w2": [ot.w2 for ot in maps],
                                   # mean variance per channel: how much each band carries, clip vs style
                                   "band_variance_content": [float(S.diagonal().mean()) for _, S in stats_c],
                                   "band_variance_style": [float(S.diagonal().mean()) for _, S in stats_s]})
