"""The per-entity colour finish: v0.1's global MKL map, with each entity's mean sent to its own painting regions.

The global finish (stwm_utils.colour) maps the clip's Lab colours with one affine map,
lab -> (1 - beta) lab + beta (mu_y + A (lab - mu_x)), which pins one palette on the whole frame.
Here the spread map A stays global (so no entity is stretched into noise), and only the mean
target changes per entity: entity k is sent to nu_k, the Lab mean of the painting entities it was
matched to in latent space, weighted by its row of the coupling. A pixel blends the entities'
shifts with its full-resolution memberships (guided filter on the source frame), so the shift
follows real outlines and does not jump in 8-pixel steps. With one entity on each side this is the
global finish exactly.
"""

from __future__ import annotations

import numpy as np

from stwm_utils.colour import _sqrtm, lab_to_rgb, rgb_to_lab

from .memberships import full_resolution


def style_entity_means(style: np.ndarray, labels: np.ndarray, stride: int) -> np.ndarray:
    """Lab mean (Ks, 3) of each painting entity: labels (hs, ws) on the latent grid, painted back at full size."""
    lab = rgb_to_lab(style.astype(np.float32) / 255).astype(np.float64)
    full = np.repeat(np.repeat(labels, stride, 0), stride, 1)
    lab = lab[:full.shape[0], :full.shape[1]]
    k = int(labels.max()) + 1
    cnt = np.bincount(full.ravel(), minlength=k).astype(np.float64)
    out = np.stack([np.bincount(full.ravel(), weights=lab[..., i].ravel(), minlength=k) for i in range(3)], 1)
    return out / np.maximum(cnt, 1)[:, None]


def entity_colour_uint8(decoded: np.ndarray, src: np.ndarray, style: np.ndarray, mem: np.ndarray,
                        targets: np.ndarray, beta: float, radius: int = 8, gf_eps: float = 1e-3,
                        eps: float = 1e-4) -> np.ndarray:
    """decoded, src: (T, H, W, 3) uint8; style: (h, w, 3) uint8; mem: (T, K, h8, w8) grid memberships of the clip
    entities; targets: (K, 3) Lab mean each clip entity is sent to. Returns the finished frames, uint8."""
    if beta <= 0:
        return decoded.copy()
    T = len(decoded)
    K = mem.shape[1]
    # pass 1: global Lab mean and covariance of the clip (as fit_mkl), and each entity's weighted Lab mean
    n, s1, s2, shift = 0, np.zeros(3), np.zeros((3, 3)), None
    ew, es = np.zeros(K), np.zeros((K, 3))
    for t in range(T):
        x = rgb_to_lab(decoded[t].astype(np.float32) / 255).reshape(-1, 3).astype(np.float64)
        W = full_resolution(mem[t], src[t], radius, gf_eps).reshape(-1, K).astype(np.float64)
        ew += W.sum(0)
        es += W.T @ x
        shift = x.mean(0) if shift is None else shift
        x -= shift
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + x.T @ x
    d = s1 / n
    mu_x = shift + d
    Sx = (s2 - n * np.outer(d, d)) / max(1, n - 1) + eps * np.eye(3)
    ref = rgb_to_lab(style.astype(np.float32) / 255).reshape(-1, 3).astype(np.float64)
    Sy = np.cov(ref, rowvar=False) + eps * np.eye(3)
    rx, rxi = _sqrtm(Sx), _sqrtm(Sx, inv=True)
    A = rxi @ _sqrtm(rx @ Sy @ rx) @ rxi
    mu_k = es / np.maximum(ew, 1e-9)[:, None]
    M = (1 - beta) * np.eye(3) + beta * A
    c_k = beta * (targets - mu_k @ A.T)                     # (K, 3): entity k's shift, beta folded in
    # pass 2: apply, each pixel's shift blended by its memberships
    out = np.empty_like(decoded)
    for t in range(T):
        lab = rgb_to_lab(decoded[t].astype(np.float32) / 255).reshape(-1, 3).astype(np.float64)
        W = full_resolution(mem[t], src[t], radius, gf_eps).reshape(-1, K).astype(np.float64)
        res = (lab @ M.T + W @ c_k).reshape(decoded[t].shape).astype(np.float32)
        out[t] = (lab_to_rgb(res) * 255 + 0.5).astype(np.uint8)
    return out
