"""Grow trees and bushes from materials cut out of the reference photo. Runs once, offline, no learned weights.

A photo of a forest almost never shows one clean, complete, isolated tree, so "segment the reference and cut a
tree out" fails. But it always shows the material (leaf clusters, bark) and the light. Those come from the photo;
the shape comes from a tiny procedural skeleton.

Canvases are float32 (H, W, 4): BGR in 0-255 and alpha in 0-1, with the foot on the last row.
"""

from __future__ import annotations

import cv2
import numpy as np

from .sprites import crop


def _noise(h: int, w: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    """(h, w) smooth noise in about 0-1, with bumps `cell` pixels wide."""
    coarse = rng.random((max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)


class Foliage:
    """Stamps of leaves, taken from the better-lit half of `mask` (H, W, bool) in a uint8 BGR photo. radius: of a
    stamp, px."""

    def __init__(self, photo: np.ndarray, mask: np.ndarray, radius: int = 14, count: int = 160, seed: int = 0):
        rng, r = np.random.default_rng(seed), radius
        inside = cv2.erode(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        inside[:r], inside[-r:], inside[:, :r], inside[:, -r:] = 0, 0, 0, 0
        ys, xs = np.nonzero(inside)
        if not len(ys):
            raise ValueError(f"no patch of foliage is {2 * r + 1} px wide: outline a larger area, or use a larger photo")
        grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
        light = cv2.blur(grey, (2 * r, 2 * r))[ys, xs]
        bright = light > np.percentile(light, 50)                   # the shadows are added back by our own shading
        ys, xs = ys[bright], xs[bright]
        pick = rng.integers(0, len(ys), count)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1] / r
        self.radius, self.stamps = r, []
        for y, x in zip(ys[pick], xs[pick]):
            colours = photo[y - r:y + r + 1, x - r:x + r + 1].astype(np.float32)
            bright = colours.mean(2)
            edge = 1 - np.sqrt(xx ** 2 + yy ** 2) + 0.9 * (_noise(2 * r + 1, 2 * r + 1, 4, rng) - .5)
            leaf = (bright - bright.mean()) / (bright.std() + 1e-3)     # dark gaps between leaves become transparent
            self.stamps.append((colours, np.clip((edge + 0.10 * leaf - 0.18) * 5, 0, 1).astype(np.float32)))

    def draw(self, canvas: np.ndarray, y: float, x: float, light: float, rng: np.random.Generator) -> None:
        """Paint one random stamp at (y, x), `light` times as bright, over what is there."""
        colours, a = self.stamps[rng.integers(len(self.stamps))]
        if rng.random() < .5:
            colours, a = colours[:, ::-1], a[:, ::-1]
        r, (h, w) = self.radius, canvas.shape[:2]
        y, x = int(y), int(x)
        if y - r < 0 or x - r < 0 or y + r + 1 > h or x + r + 1 > w:
            return
        view, a = canvas[y - r:y + r + 1, x - r:x + r + 1], a[..., None]
        view[..., :3] = view[..., :3] * (1 - a) + np.clip(colours * light, 0, 255) * a
        view[..., 3:] = view[..., 3:] * (1 - a) + a


def _limb(canvas: np.ndarray, bark: np.ndarray, p: np.ndarray, q: np.ndarray, width: float, rng: np.random.Generator) -> None:
    """A straight piece of wood from p to q (x, y), shaded as a lit cylinder with the bark's texture."""
    h, w = canvas.shape[:2]
    for t in np.linspace(0, 1, 2 * int(np.hypot(*(q - p))) + 2):
        x, y = p + t * (q - p)
        x0, x1, row = int(round(x - width / 2)), int(round(x + width / 2)) + 1, int(round(y))
        if row < 0 or row >= h or x0 < 0 or x1 > w:
            continue
        across = np.linspace(-1, 1, x1 - x0)
        shade = .45 + .65 * np.sqrt(np.clip(1 - (across * .9 + .25) ** 2, 0, 1))
        texture = bark[row % bark.shape[0], np.linspace(0, bark.shape[1] - 1, x1 - x0).astype(int)]
        canvas[row, x0:x1, :3], canvas[row, x0:x1, 3] = texture * shade[:, None], 1


def _branch(canvas: np.ndarray, bark: np.ndarray, p: np.ndarray, angle: float, length: float, width: float, depth: int,
            tips: list[tuple[float, float]], rng: np.random.Generator, spread: float) -> None:
    """Draw a branch and, `depth` times, two or three thinner ones from its end. Collects where leaves grow."""
    for _ in range(6):
        angle += rng.normal(0, .07)
        q = p + length / 6 * np.array([np.sin(angle), -np.cos(angle)])
        _limb(canvas, bark, p, q, width, rng)
        p, width = q, width * .95
    if depth <= 2:
        tips.append((p[1], p[0]))
    if depth == 0:
        return
    for side in (-1, 1) if rng.random() < .7 else (-1, 0, 1):
        _branch(canvas, bark, p, angle + side * spread * rng.uniform(.7, 1.3), length * rng.uniform(.68, .86), width * .66,
                depth - 1, tips, rng, spread)


def grow_tree(foliage: Foliage, bark: np.ndarray, seed: int = 0, height: int = 640, width: int = 700, trunk: float = .17,
              spread: float = .40) -> np.ndarray:
    """trunk: length of the first piece of wood, as a share of the height. spread: angle between branches, radians."""
    rng, canvas, tips = np.random.default_rng(seed), np.zeros((height, width, 4), np.float32), []
    _branch(canvas, bark, np.array([width / 2, height - 2.]), rng.normal(0, .04), height * trunk, height * .045, 5, tips, rng, spread)
    t = np.array(tips, float)
    cy, cx = t.mean(0)
    ry, rx = np.ptp(t, axis=0) / 2 + 1
    leaves = np.repeat(t, 9, 0) + rng.normal(0, foliage.radius * 1.15, (len(t) * 9, 2))
    # fill the inside of the crown too, so that no sky shows through a ring of leaves
    a, q = rng.uniform(0, 2 * np.pi, len(leaves) // 2), np.sqrt(rng.random(len(leaves) // 2)) * .72
    leaves = np.concatenate([leaves, np.stack([cy + ry * q * np.sin(a), cx + rx * q * np.cos(a)], 1)])
    # painter's order: inside, low and dark first; outside, high and bright last
    depth = (leaves[:, 1] - cx) / rx * .35 + (leaves[:, 0] - cy) / ry * .8
    for i in np.argsort(depth + rng.normal(0, .35, len(depth)))[::-1]:
        foliage.draw(canvas, *leaves[i], float(np.clip(.78 - .30 * depth[i] + rng.normal(0, .06), .35, 1.25)), rng)
    return crop(canvas)


def grow_bush(foliage: Foliage, seed: int = 0, height: int = 260, width: int = 330, leaves: int = 420) -> np.ndarray:
    """Three to five overlapping lumps of leaves."""
    rng, canvas = np.random.default_rng(seed), np.zeros((height, width, 4), np.float32)
    k = rng.integers(3, 6)
    lumps = np.stack([rng.uniform(.28, .72, k) * width, rng.uniform(.45, .7, k) * height, rng.uniform(.18, .27, k) * width], 1)
    points = []
    for x, y, r in lumps:
        a, q = rng.uniform(0, 2 * np.pi, leaves // k), np.sqrt(rng.random(leaves // k)) * r
        points.append(np.stack([np.minimum(y + q * np.sin(a), height - foliage.radius - 2), x + q * np.cos(a)], 1))
    points = np.concatenate(points)
    depth = (points[:, 0] - points[:, 0].mean()) / points[:, 0].std() * .5 + (points[:, 1] - width / 2) / width * .5
    for i in np.argsort(depth + rng.normal(0, .4, len(depth)))[::-1]:
        foliage.draw(canvas, *points[i], float(np.clip(.80 - .25 * depth[i], .35, 1.25)), rng)
    return crop(canvas)
