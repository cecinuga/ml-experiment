"""Scores that ask no neural network, because the painter was trained to please one.

    lines     do the lines of A still run the same way, where A has its strongest ones? 1 = yes, 0 = no better than
              chance. New lines elsewhere, such as stripes on a door, cost nothing
    colour    distance to B's colours
    texture   distance to B's patterns: patches of 7 x 7 brightnesses at three scales, whatever the contrast
    seams     how much the brightness jumps across the borders of the 4 x 4 cells, compared with inside them: 1 in a
              photo, more where the patches can still be seen

Of a set of pairs `covered` tells which share of the two distances a way has covered: 0 = as far from B as A was, 1 = B
itself. It compares the sums over all pairs. A mean of each pair's own share would be ruled by the few pairs that were
alike from the start, where a small change is a large share.

Lines and texture pull against each other. A copy of A has all lines and no texture of B, the bare patches have all of
B's texture and hardly a line of A. A good picture has both.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import torch
from stwm_utils.colour import mkl_colour_uint8
from stwm_utils.data import to_uint8
from stwm_utils.metrics import lab_cloud, sliced_w2

from .features import CELL, Features
from .painter import Painter
from .transfer import CutOut, Pair, paint, paint_slowly, prepare

RIM = 8                     # pixels next to the outline that no score looks at: there the background decides
STRONGEST = 0.1             # share of A's pixels that count as its lines
PATCH, SCALES = 7, 3        # of the texture score
KEEPS = 0.0, 0.5, 1.0


def orientation(luma: np.ndarray) -> np.ndarray:
    """(H, W) float32 -> (H, W, 2): how strongly and in which direction the brightness changes, as a vector that turns
    twice as fast as the direction. So a line from dark to light and one from light to dark count as the same."""
    dx, dy = (cv2.Sobel(luma, cv2.CV_32F, *d) for d in ((1, 0), (0, 1)))
    xx, xy, yy = (cv2.GaussianBlur(p, (0, 0), 1.5) for p in (dx * dx, dx * dy, dy * dy))
    return np.stack([xx - yy, 2 * xy], 2)


def lines_kept(y: np.ndarray, a: np.ndarray, inside: np.ndarray) -> float:
    """y, a: (H, W) float32 brightness. inside: (H, W) bool. The mean of cos(2 x angle between the lines of y and A)."""
    of_y, of_a = orientation(y)[inside], orientation(a)[inside]
    strength = np.linalg.norm(of_a, axis=1)
    lines = strength >= np.quantile(strength, 1 - STRONGEST)
    of_y, of_a = of_y[lines], of_a[lines]
    size = np.linalg.norm(of_y, axis=1) * np.linalg.norm(of_a, axis=1)
    return float(((of_y * of_a).sum(1) / np.maximum(size, 1e-9)).mean())


def patches(luma: np.ndarray, inside: np.ndarray) -> list[np.ndarray]:
    """For each scale (N, 49): the patches that lie inside, without their mean and in units of the object's contrast.
    Brightness and contrast are the business of the colour score: to recolour an object must not look like progress."""
    luma, out = luma / max(luma[inside].std(), 1e-3), []
    for _ in range(SCALES):
        whole = cv2.erode(inside.astype(np.uint8), np.ones((PATCH, PATCH)), borderValue=0) > 0
        rows, columns = np.where(whole)
        if len(rows) >= 64:
            view = np.lib.stride_tricks.sliding_window_view(luma, (PATCH, PATCH))
            found = view[rows - PATCH // 2, columns - PATCH // 2].reshape(len(rows), -1)
            out.append(found - found.mean(1, keepdims=True))
        luma = cv2.resize(luma, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        inside = cv2.resize(inside.astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) > 0.99
    return out


def pattern_distance(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    """Sliced Wasserstein distance between two sets of patches, summed over the scales that both have."""
    return sum(sliced_w2(p, q) for p, q in zip(a, b))


def seams(luma: np.ndarray, inside: np.ndarray) -> float:
    """Mean jump of brightness across the cells' borders, over the mean jump inside the cells."""
    at_border, within = [], []
    for picture, ok in ((luma, inside), (luma.T, inside.T)):
        jump = np.abs(np.diff(picture, axis=1))
        ok = ok[:, 1:] & ok[:, :-1]
        border = np.arange(1, picture.shape[1]) % CELL == 0
        at_border.append(jump[:, border][ok[:, border]])
        within.append(jump[:, ~border][ok[:, ~border]])
    return float(np.concatenate(at_border).mean() / max(np.concatenate(within).mean(), 1e-6))


def brightness(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)


class Judge:
    """Scores pictures of one pair. Everything that depends only on the photos is computed once."""

    def __init__(self, a: CutOut, b: CutOut) -> None:
        self.a, b_u8 = to_uint8(a.photo[0]), to_uint8(b.photo[0])
        rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RIM + 1,) * 2)
        self.inside, inside_b = (cv2.erode((c.mask[0, 0].numpy() > 0.5).astype(np.uint8), rim, borderValue=0) > 0
                                 for c in (a, b))
        if self.inside.sum() < 1000 or inside_b.sum() < 1000:
            raise ValueError("the object is too thin to be scored")
        self.colours_b, self.patches_b = lab_cloud(b_u8[inside_b]), patches(brightness(b_u8), inside_b)

    def __call__(self, y: np.ndarray) -> dict[str, float]:
        """y: (H, W, 3) uint8, A's square after the transfer."""
        luma = brightness(y)
        return {"lines": lines_kept(luma, brightness(self.a), self.inside),
                "colour": sliced_w2(lab_cloud(y[self.inside]), self.colours_b),
                "texture": pattern_distance(patches(luma, self.inside), self.patches_b),
                "seams": seams(luma, self.inside)}


def covered(after: np.ndarray, before: np.ndarray, draws: int = 1000) -> tuple[float, float]:
    """Distances to B of N pairs, after a transfer and before it -> (share of the distance covered, its standard
    error). The error is the spread of the share when the pairs are drawn anew, with replacement."""
    again = np.random.default_rng(0).integers(0, len(after), (draws, len(after)))
    return 1 - after.sum() / before.sum(), float((1 - after[again].sum(1) / before[again].sum(1)).std())


def recoloured(a: CutOut, b: CutOut) -> np.ndarray:
    """The classical answer: A's object with the mean and the covariance of B's colours, by the optimal linear map."""
    out, inside = to_uint8(a.photo[0]), a.mask[0, 0].numpy() > 0.5
    out[inside] = mkl_colour_uint8(out[inside][None, None], to_uint8(b.photo[0])[b.mask[0, 0].numpy() > 0.5][None])[0, 0]
    return out


def all_ways(features: Features, painters: dict[str, Painter], a: CutOut, b: CutOut, pieces: int,
             slow: bool) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """A's square after each way of the transfer, {name: (size, size, 3) uint8}, and the seconds of the two that count."""
    since = time.perf_counter()
    pair: Pair = prepare(features, a, b, pieces)
    prepared = time.perf_counter() - since

    def finish(picture: torch.Tensor) -> np.ndarray:
        return to_uint8(torch.lerp(a.photo, picture, a.mask)[0])

    ways = {"A as it is": to_uint8(a.photo[0]), "recoloured": recoloured(a, b), "bare patches": finish(pair.mosaic)}
    seconds = {}
    for name, painter in painters.items():
        for keep in KEEPS:
            since = time.perf_counter()
            ways[f"{name}, keep {keep:g}"] = finish(paint(painter, pair, keep))
            seconds["painter"] = prepared + time.perf_counter() - since
    if slow:
        since = time.perf_counter()
        ways["slow way"] = finish(paint_slowly(features, pair))
        seconds["slow way"] = prepared + time.perf_counter() - since
    return ways, seconds


def partners(kinds: list[str], seed: int = 0) -> list[int]:
    """For each object the number of the one whose look it takes: each is used once, and never by its own kind.

    A random shuffle, then every pair of one kind swaps its partner with a pair where that leaves two mixed ones."""
    order = np.random.default_rng(seed).permutation(len(kinds)).tolist()
    for i, kind in enumerate(kinds):
        if kinds[order[i]] == kind:
            j = next((j for j in range(len(kinds)) if kinds[order[j]] != kind and kinds[j] != kinds[order[i]]), None)
            if j is None:
                raise ValueError("more than half of the objects are of one kind")
            order[i], order[j] = order[j], order[i]
    return order
