"""Toy streets with exact masks: enough to test every stage without downloading anything."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .classes import STREET_NAMES
from .data import Pack, PackWriter, Photo, encode


def _disc(x: float, y: float, rx: float, ry: float, n: int = 24) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + rx * np.cos(a), y + ry * np.sin(a)], 1)


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def toy_object(name: str, x: float, foot: float, h: float) -> list[np.ndarray]:
    """Rings of one object, `h` px tall, standing at (x, foot)."""
    if name == "street lamp":
        t = .02 * h
        return [np.array([[x - t, foot], [x - t, foot - h], [x + .22 * h, foot - h], [x + .22 * h, foot - .94 * h],
                          [x + t, foot - .96 * h], [x + t, foot]])]
    if name == "car":
        w = .95 * h
        return [np.array([[x - w, foot], [x - w, foot - .55 * h], [x - .5 * w, foot - .6 * h], [x - .3 * w, foot - h],
                          [x + .4 * w, foot - h], [x + .6 * w, foot - .55 * h], [x + w, foot - .5 * h], [x + w, foot]])]
    if name == "person":
        return [_box(x - .14 * h, foot - .8 * h, x + .14 * h, foot), _disc(x, foot - .9 * h, .09 * h, .1 * h)]
    if name == "trash can":
        return [np.array([[x - .28 * h, foot], [x - .36 * h, foot - h], [x + .36 * h, foot - h], [x + .28 * h, foot]])]
    raise ValueError(name)


COLOURS = {"street lamp": (60, 60, 60), "car": (40, 40, 200), "person": (190, 120, 40), "trash can": (50, 140, 50)}
HEIGHTS = {"street lamp": (.5, .8), "car": (.12, .22), "person": (.2, .35), "trash can": (.1, .16)}


def toy_photo(rng: np.random.Generator, number: int, size: tuple[int, int] = (240, 320)) -> tuple[Photo, np.ndarray]:
    """Sky, asphalt and three to six objects. Returns the labels and the uint8 BGR picture."""
    h, w = size
    image = np.empty((h, w, 3), np.uint8)
    image[:h // 2], image[h // 2:] = (225, 205, 180), (120, 118, 115)
    image = np.clip(image * rng.uniform(.75, 1.1) + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)
    photo = Photo(number, size, np.ones(len(STREET_NAMES), bool))
    feet = np.sort(rng.uniform(.6, .97, rng.integers(3, 7))) * h                            # far objects first
    for foot in feet:
        name = str(rng.choice(list(COLOURS)))
        rings = toy_object(name, rng.uniform(.1, .9) * w, foot, rng.uniform(*HEIGHTS[name]) * h)
        colour = np.clip(np.array(COLOURS[name]) + rng.integers(-25, 26, 3), 0, 255).tolist()
        for ring in rings:
            cv2.fillPoly(image, [np.round(ring).astype(np.int32)], colour)
        photo.objects.append((STREET_NAMES.index(name), [np.clip(r, 0, (w, h)).astype(np.float32) for r in rings]))
    return photo, image


def toy_streets(folder: Path, count: int, seed: int) -> Pack:
    """Write a pack of `count` toy photos into `folder` and open it."""
    rng = np.random.default_rng(seed)
    with PackWriter(folder, STREET_NAMES) as writer:
        for n in range(count):
            photo, image = toy_photo(rng, n)
            writer.add(photo, encode(image), photo.size)
    return Pack(folder)
