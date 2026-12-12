"""STWM's transfer step: style transfer as closed-form optimal transport in latent space. Zero weights.

The theory in short (details in the README):

* Model the clip's content latents as a Gaussian N(mu_c, S_c) and the style
  image's latents as N(mu_s, S_s), both clip-level (all frames pooled).
* The map that turns the first into the second while moving every vector as
  little as possible (the Monge map, Gaussian case) is affine:

      T(z) = mu_s + A (z - mu_c),   A = S_c^-1/2 (S_c^1/2 S_s S_c^1/2)^1/2 S_c^-1/2

* The knob slides along the straight transport path (McCann interpolation):
  T_alpha(z) = (1 - alpha) z + alpha T(z). With content measured as "how far the
  latents moved" and style as squared W2 distance, minimising L_v + lambda L_s gives
  exactly this path at alpha = lambda / (1 + lambda). Along it the remaining style
  distance is (1 - alpha) W, so the "fraction of style distance closed" rho
  (W2^2 sense) is 1 - (1 - alpha)^2, and alpha = 1 - sqrt(1 - rho).
* The map is one affine function applied at every position of every frame, so it
  commutes with any warp: if the content latents move coherently, so do the
  stylised ones. Coherence comes for free, with no optical flow.
* Multi-band (optional, ``bands``): blur the frames at increasing sigmas s_1 < ... < s_K
  and encode each version, L_k = enc(blur_{s_k} x). Band k is L_k - L_{k+1}, the latent
  detail that disappears between those two blurs; the last band is L_K, the coarse base.
  Every band gets its own map, fitted on that band of the clip and of the style image,
  and the moved bands are summed before the decoder. The bands add up to enc(x) (the sum
  telescopes), so alpha = 0 is still the input, and each map is still one affine function
  for the whole clip, so the coherence argument holds band by band.

The colour finish is the same idea in 3D: the Monge-Kantorovich linear (MKL)
map between the Lab colour distributions of the output clip and the style image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def lam_to_alpha(lam: float) -> float:
    """The trade-off weight lambda of L_v + lambda L_s -> the position alpha on the transport path."""
    return lam / (1.0 + lam)


def rho_to_alpha(rho: float) -> float:
    """The share rho of the (squared) style distance to close -> alpha."""
    return 1.0 - math.sqrt(max(0.0, 1.0 - rho))


def _sym_sqrt(S: torch.Tensor, inverse: bool = False, floor: float = 1e-10) -> torch.Tensor:
    """S^1/2 (or S^-1/2) of a symmetric PSD matrix, eigenvalues floored for stability."""
    w, V = torch.linalg.eigh(S)
    w = w.clamp_min(floor)
    d = w.rsqrt() if inverse else w.sqrt()
    return (V * d) @ V.T


@dataclass
class GaussianOT:
    """The fitted map (float64): T(z) = mu_s + A (z - mu_c)."""

    mu_c: torch.Tensor
    mu_s: torch.Tensor
    A: torch.Tensor
    w2: float  # Wasserstein-2 distance between the two Gaussians

    def apply(self, z: torch.Tensor, alpha: float) -> torch.Tensor:
        """z: (..., C, h, w) standardised latents -> moved by alpha along the transport path."""
        if alpha == 0:
            return z
        c = z.shape[-3]
        flat = z.movedim(-3, -1).reshape(-1, c).double()
        moved = self.mu_s + (flat - self.mu_c) @ self.A.T
        out = flat + alpha * (moved - flat)
        return out.to(z.dtype).reshape(*z.movedim(-3, -1).shape).movedim(-1, -3)


def fit_gaussian(z: torch.Tensor, max_points: int = 200_000, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and covariance (float64) of a latent cloud given as (..., C, h, w): every position is a sample."""
    c = z.shape[-3]
    x = z.movedim(-3, -1).reshape(-1, c).double()
    if x.shape[0] > max_points:
        g = torch.Generator().manual_seed(seed)
        x = x[torch.randperm(x.shape[0], generator=g)[:max_points]]
    mu = x.mean(0)
    xc = x - mu
    return mu, (xc.T @ xc) / max(1, x.shape[0] - 1)


def w2_gaussian(mu1, S1, mu2, S2) -> float:
    """Closed-form W2 between Gaussians: |mu1 - mu2|^2 + tr(S1 + S2 - 2 (S1^1/2 S2 S1^1/2)^1/2)."""
    r1 = _sym_sqrt(S1)
    cross = _sym_sqrt(r1 @ S2 @ r1)
    val = (mu1 - mu2).square().sum() + torch.trace(S1 + S2 - 2 * cross)
    return float(val.clamp_min(0).sqrt())


def ot_from_stats(mu_c: torch.Tensor, S_c: torch.Tensor, mu_s: torch.Tensor, S_s: torch.Tensor,
                  eps: float = 1e-3) -> GaussianOT:
    """The Gaussian Monge map from (mu_c, S_c) to (mu_s, S_s), all float64.

    eps regularises both covariances (S + eps I): with a few thousand samples in a
    couple of hundred dimensions the smallest eigenvalues are noise, and their
    inverse square roots would amplify it.
    """
    eye = torch.eye(S_c.shape[0], dtype=S_c.dtype)
    S_c, S_s = S_c + eps * eye, S_s + eps * eye
    rc, rci = _sym_sqrt(S_c), _sym_sqrt(S_c, inverse=True)
    A = rci @ _sym_sqrt(rc @ S_s @ rc) @ rci
    return GaussianOT(mu_c=mu_c, mu_s=mu_s, A=A, w2=w2_gaussian(mu_c, S_c, mu_s, S_s))


def fit_ot(content: torch.Tensor, style: torch.Tensor, eps: float = 1e-3) -> GaussianOT:
    """Fit the clip-level map from the content latents (all frames) to the style latents."""
    mu_c, S_c = fit_gaussian(content)
    mu_s, S_s = fit_gaussian(style)
    return ot_from_stats(mu_c, S_c, mu_s, S_s, eps)


# ---------------------------------------------------------------------------- bands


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


# ---------------------------------------------------------------------------- colour


def _cvt(x: np.ndarray, code: str) -> np.ndarray:
    """An OpenCV colour conversion (cv2.<code>) on float32 pixels of any shape (..., 3)."""
    import cv2

    return cv2.cvtColor(x.reshape(-1, 1, 3).astype(np.float32), getattr(cv2, code)).reshape(x.shape)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """float RGB in [0, 1], (..., 3) -> Lab (L in [0, 100])."""
    return _cvt(rgb, "COLOR_RGB2LAB")


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Lab (..., 3) -> float RGB, clipped to [0, 1]."""
    return np.clip(_cvt(lab, "COLOR_LAB2RGB"), 0, 1)


def _sqrtm(S: np.ndarray, inv: bool = False) -> np.ndarray:
    """S^1/2 (or S^-1/2) of a symmetric PSD 3x3 matrix, eigenvalues floored for stability."""
    w, V = np.linalg.eigh(S)
    w = np.clip(w, 1e-10, None)
    return (V * (w ** (-0.5 if inv else 0.5))) @ V.T


@dataclass
class LabMap:
    """The colour finish as one affine map in Lab, the blend beta folded in: lab -> M lab + c."""

    M: np.ndarray  # (3, 3) float64
    c: np.ndarray  # (3,) float64

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """Float RGB in [0, 1], (..., 3) -> mapped float32 RGB, clipped to [0, 1]."""
        lab = rgb_to_lab(rgb).reshape(-1, 3).astype(np.float64)
        return lab_to_rgb((lab @ self.M.T + self.c).reshape(rgb.shape).astype(np.float32))


def fit_mkl(chunks, style: np.ndarray, beta: float = 1.0, eps: float = 1e-4) -> LabMap:
    """Fit the Monge-Kantorovich linear colour map from a clip to a style image, in Lab.

    chunks: the clip as an iterable of float RGB arrays in [0, 1], (..., 3), e.g. a few frames
    at a time: the Lab mean and covariance are accumulated in float64 (around the first
    chunk's mean, so the sums do not cancel), and only one chunk is converted at a time.
    style: (h, w, 3) float RGB. beta blends with the input: 0 = identity, 1 = the style's Lab
    mean and covariance exactly. T(x) = mu_y + A (x - mu_x) with A the Gaussian Monge map, and
    x + beta (T(x) - x) = M x + c.
    """
    n, s1, s2, shift = 0, np.zeros(3), np.zeros((3, 3)), None
    for chunk in chunks:
        x = rgb_to_lab(chunk).reshape(-1, 3).astype(np.float64)
        shift = x.mean(0) if shift is None else shift
        x -= shift
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.T @ x
    if not n:
        raise ValueError("fit_mkl needs at least one pixel")
    d = s1 / n
    mu_x = shift + d
    Sx = (s2 - n * np.outer(d, d)) / max(1, n - 1) + eps * np.eye(3)
    ref = rgb_to_lab(style).reshape(-1, 3).astype(np.float64)
    mu_y, Sy = ref.mean(0), np.cov(ref, rowvar=False) + eps * np.eye(3)
    rx, rxi = _sqrtm(Sx), _sqrtm(Sx, inv=True)
    A = rxi @ _sqrtm(rx @ Sy @ rx) @ rxi
    return LabMap(M=(1 - beta) * np.eye(3) + beta * A, c=beta * (mu_y - A @ mu_x))


def mkl_colour(frames: np.ndarray, style: np.ndarray, beta: float = 1.0, eps: float = 1e-4,
               chunk: int = 8) -> np.ndarray:
    """Monge-Kantorovich linear colour transfer in Lab, one map fitted on the whole clip.

    frames: (T, H, W, 3) float RGB in [0, 1]; style: (h, w, 3). beta blends with the input
    (0 = unchanged, 1 = the style's Lab mean and covariance exactly). One global map per
    clip, so it cannot add flicker. Fitted and applied `chunk` frames at a time, so the
    working memory does not grow with the clip (whole-clip float64 Lab copies cost about
    40 MB per 480p frame).
    """
    if beta <= 0:
        return frames
    lab_map = fit_mkl((frames[i:i + chunk] for i in range(0, len(frames), chunk)), style, beta, eps)
    out = np.empty(frames.shape, np.float32)
    for i in range(0, len(frames), chunk):
        out[i:i + chunk] = lab_map.apply(frames[i:i + chunk])
    return out


def mkl_colour_uint8(frames: np.ndarray, style: np.ndarray, beta: float = 1.0, eps: float = 1e-4,
                     chunk: int = 8) -> np.ndarray:
    """mkl_colour for uint8 frames (T, H, W, 3) and style (h, w, 3), returning uint8 frames.

    The same result as converting the clip to float, calling mkl_colour and rounding back,
    but only `chunk` frames are ever in float at once.
    """
    if beta <= 0:
        return frames.copy()
    to_float = lambda a: a.astype(np.float32) / 255  # noqa: E731
    lab_map = fit_mkl((to_float(frames[i:i + chunk]) for i in range(0, len(frames), chunk)), to_float(style),
                      beta, eps)
    out = np.empty_like(frames)
    for i in range(0, len(frames), chunk):
        out[i:i + chunk] = (lab_map.apply(to_float(frames[i:i + chunk])) * 255 + 0.5).astype(np.uint8)
    return out
