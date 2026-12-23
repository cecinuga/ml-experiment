"""Guess background that no camera has seen. No learned weights.

Both functions take a uint8 image (H, W, 3) and a bool hole (H, W), and return a filled copy.
"""

from __future__ import annotations

import cv2
import numpy as np


def smooth_fill(image: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Average the known pixels down a pyramid, then copy coarse values up into the holes ("push-pull", a
    normalized convolution, Knutsson & Westin 1993). Linear in the pixels, no iterations; smooth, no texture."""
    x, w = image.astype(np.float32), (~hole).astype(np.float32)
    x = x * w[..., None]
    pyramid = [(x, w)]
    while min(pyramid[-1][1].shape) > 2:
        x, w = pyramid[-1]
        half = ((x.shape[1] + 1) // 2, (x.shape[0] + 1) // 2)
        x, w = cv2.resize(x, half, interpolation=cv2.INTER_AREA), cv2.resize(w, half, interpolation=cv2.INTER_AREA)
        k = np.minimum(1, 4 * w) / np.maximum(w, 1e-6)          # one known pixel in four is enough: stay local
        pyramid.append((x * k[..., None], w * k))
    x, w = pyramid[-1]
    up = x / np.maximum(w, 1e-4)[..., None]
    for x, w in pyramid[-2::-1]:
        up = cv2.resize(up, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
        up = x + up * (1 - np.minimum(w, 1))[..., None]
    out = np.clip(up, 0, 255).astype(np.uint8)
    out[~hole] = image[~hole]
    return out


def patch_fill(image: np.ndarray, hole: np.ndarray, usable: np.ndarray, directions: int = 16,
               radii: tuple[float, ...] = (1.05, 1.5, 2.1), ring: int = 6) -> np.ndarray:
    """Copy one nearby patch of real background into the hole, then give it the hole's low frequencies.

    The candidates are shifts on a few circles around the hole. The best one is the shift whose border matches
    the border of the hole: a single choice among about 48 for the whole region, no matching per pixel. The
    colour drift is removed by adding the difference of the two smooth fills, so the seam vanishes and the
    texture stays sharp. usable: (H, W) bool, pixels that may be copied.
    """
    smooth = smooth_fill(image, hole | ~usable)
    ys, xs = np.nonzero(hole)
    if len(ys) == 0:
        return image.copy()
    height, width = hole.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    known = ~hole & usable
    around = cv2.dilate(hole.astype(np.uint8), np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)).astype(bool) & known
    by, bx = np.nonzero(around)
    if len(by) == 0:
        return smooth
    pick = np.linspace(0, len(by) - 1, min(400, len(by))).astype(int)
    by, bx = by[pick], bx[pick]
    pick = np.linspace(0, len(ys) - 1, min(400, len(ys))).astype(int)
    hy, hx = ys[pick], xs[pick]
    low = cv2.blur(smooth, (9, 9)).astype(np.float32)
    border = image[by, bx].astype(np.float32)
    best = None
    for r in radii:
        for angle in np.arange(directions) * 2 * np.pi / directions:
            dy, dx = int(round(np.sin(angle) * r * (y1 - y0))), int(round(np.cos(angle) * r * (x1 - x0)))
            a, b, c, d = by + dy, bx + dx, hy + dy, hx + dx
            if min(a.min(), c.min()) < 0 or max(a.max(), c.max()) >= height or min(b.min(), d.min()) < 0 \
                    or max(b.max(), d.max()) >= width:
                continue
            missing = 1 - known[c, d].mean()
            error = np.abs(image[a, b] - border).mean() + 200 * missing + .15 * np.abs(low[c, d] - low[hy, hx]).mean()
            if best is None or error < best[0]:
                best = (error, dy, dx)
    if best is None:
        return smooth
    _, dy, dx = best
    real = known[ys + dy, xs + dx]
    out = smooth.astype(np.float32)
    moved = image[ys + dy, xs + dx].astype(np.float32) - low[ys + dy, xs + dx] + low[ys, xs]
    out[ys[real], xs[real]] = moved[real]
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[~hole] = image[~hole]
    return out
