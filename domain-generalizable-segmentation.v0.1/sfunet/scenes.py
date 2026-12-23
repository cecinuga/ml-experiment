"""The drawn benchmark: touching ellipses and rectangles in one training domain and four unseen ones.

It is built so that the shortcut is known. In the source domain ellipses are reddish and rectangles
bluish, so colour predicts the class perfectly; each unseen domain breaks that rule in its own way, and
only shape holds everywhere. Objects of the same class often touch, so they can only be told apart by
their outline.

The labels are free (the scene is drawn from them) and no file is read. Every function draws from the
NumPy generator it is given, so a seed fixes the scenes.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

SIZE_PX = 64
ELLIPSE, RECTANGLE = 1, 2
N_CLASSES = 3                       # background, ellipse, rectangle
SOURCE = "source"                   # reddish ellipses, bluish rectangles, dark grey background: the training domain
UNSEEN = ("swapped",                # the source with the two colours exchanged
          "inverted",               # dark objects of random colours on a light, striped background
          "lowquality",             # grey on grey, blurred, noisy
          "aerial")                 # half the size, about three times as many objects, random colours
DOMAINS = (SOURCE,) + UNSEEN

REDDISH, BLUISH = (0.85, 0.25, 0.2), (0.2, 0.3, 0.85)
OBJECT_COLOUR_JITTER = 0.04         # spread of the colour of single objects around their class's
MIN_DRAWN_PX, MIN_VISIBLE_PX = 20, 15       # at scale 1: smaller objects are not drawn; more hidden ones are erased


def make_layout(rng: np.random.Generator, scale: float = 1.0, size: int = SIZE_PX,
                crowd: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """One scene's labels: (sem, inst), both (size, size) int64; objects are numbered 1..K.

    scale < 1: smaller and more numerous objects. crowd: multiplies the number of objects.
    """
    sem, inst = np.zeros((2, size, size), np.int64)
    yy, xx = np.mgrid[0:size, 0:size]
    placed: list[tuple[float, float, float]] = []       # centre x, centre y, radius
    for _ in range(int(crowd * rng.integers(3, 7) / scale ** 1.5)):
        cls = rng.integers(1, N_CLASSES)
        a, b = rng.uniform(5, 11, 2) * scale
        if placed and rng.random() < 0.6:               # touch, or partly cover, an earlier object
            px, py, pr = placed[rng.integers(len(placed))]
            direction = rng.uniform(0, 2 * math.pi)
            d = (pr + max(a, b)) * rng.uniform(0.7, 1.0)
            cx, cy = px + d * math.cos(direction), py + d * math.sin(direction)
        else:
            cx, cy = rng.uniform(8, size - 8, 2)
        th = rng.uniform(0, math.pi)
        u = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
        v = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
        m = (u / a) ** 2 + (v / b) ** 2 <= 1 if cls == ELLIPSE else (abs(u) <= a) & (abs(v) <= b)
        if m.sum() < MIN_DRAWN_PX * scale ** 2:
            continue
        placed.append((cx, cy, max(a, b)))
        sem[m], inst[m] = cls, len(placed)
    return _drop_hidden(sem, inst, MIN_VISIBLE_PX * scale ** 2)


def _drop_hidden(sem: np.ndarray, inst: np.ndarray, min_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Erase the objects that later ones cover almost completely, and renumber the rest 1..K."""
    visible = np.zeros_like(inst)
    for k in range(1, inst.max() + 1):
        m = inst == k
        if m.sum() >= min_px:
            visible[m] = visible.max() + 1
        else:
            sem[m] = 0
    return sem, visible


def render(sem: np.ndarray, inst: np.ndarray, domain: str, rng: np.random.Generator) -> np.ndarray:
    """Draw a scene in a domain's style. Returns (3, H, W) float32 in 0-1."""
    noise, stripes, blurred = 0.03, 0.0, False
    if domain in (SOURCE, "swapped"):
        background = (0.25, 0.25, 0.25)
        colours = (REDDISH, BLUISH) if domain == SOURCE else (BLUISH, REDDISH)
    elif domain == "inverted":
        background, colours, stripes = (0.8, 0.75, 0.7), rng.uniform(0.0, 0.35, (2, 3)), 0.15
    elif domain == "aerial":
        background, colours, noise, stripes = (0.45, 0.45, 0.47), rng.uniform(0.0, 1.0, (2, 3)), 0.05, 0.05
    elif domain == "lowquality":
        grey = rng.uniform(0.4, 0.5)
        background, colours, noise, blurred = (grey,) * 3, ((grey + 0.15,) * 3, (grey + 0.12,) * 3), 0.08, True
    else:
        raise ValueError(f"unknown domain {domain!r}: use one of {', '.join(DOMAINS)}")
    h, w = sem.shape
    img = np.empty((3, h, w), np.float32)
    img[:] = np.reshape(background, (3, 1, 1))
    for k in range(1, inst.max() + 1):
        m = inst == k
        colour = np.asarray(colours[sem[m][0] - 1]) + rng.normal(0, OBJECT_COLOUR_JITTER, 3)
        img[:, m] = colour[:, None]
    if stripes:
        yy, xx = np.mgrid[0:h, 0:w]
        frequency = rng.uniform(0.3, 0.8)
        img += (sem == 0) * (stripes * np.sin(frequency * (xx + rng.uniform(0, 1) * yy)))
    if blurred:
        img = np.stack([gaussian_filter(channel, 1.2) for channel in img])
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 1).astype(np.float32)


def draw_batch(domain: str, n: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """n scenes of a domain: images (n, 3, H, W) float32 in 0-1, and sem and inst (n, H, W) int64."""
    layouts = [make_layout(rng, scale=0.5 if domain == "aerial" else 1.0) for _ in range(n)]
    images = [render(sem, inst, domain, rng) for sem, inst in layouts]
    sems, insts = zip(*layouts)
    return tuple(torch.from_numpy(np.stack(arrays)) for arrays in (images, sems, insts))
