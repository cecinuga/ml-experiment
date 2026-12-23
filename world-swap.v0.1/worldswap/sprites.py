"""The reference world as a set of cut-outs that share one look.

Built once per world, offline, from a few photos. Every sprite is first moved to the light of the main photo,
so whatever is placed later speaks the same visual language. No learned weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from .fill import smooth_fill
from .light import light_table, scene_light

GRID = 48               # height in cells of the coarse silhouettes compared when a sprite is chosen
TALLEST = 640           # sprites are stored at most this many pixels tall


@dataclass(frozen=True, eq=False)
class Sprite:
    """image: (h, w, 4) uint8 BGR + alpha, foot on the last row. light: `scene_light` of its world."""

    id: int
    concept: str
    image: np.ndarray
    light: np.ndarray

    @property
    def aspect(self) -> float:
        return self.image.shape[0] / self.image.shape[1]

    @cached_property
    def mips(self) -> list[np.ndarray]:
        """The image at full size, half, a quarter, ...: drawing from the right one avoids shimmer."""
        out = [self.image]
        while min(out[-1].shape[:2]) > 12:
            out.append(cv2.resize(out[-1], (out[-1].shape[1] // 2, out[-1].shape[0] // 2), interpolation=cv2.INTER_AREA))
        return out

    @cached_property
    def silhouette(self) -> np.ndarray:
        """Alpha, GRID cells tall."""
        h, w = self.image.shape[:2]
        return cv2.resize(self.image[..., 3], (max(1, round(GRID * w / h)), GRID), interpolation=cv2.INTER_AREA)

    @cached_property
    def foot(self) -> tuple[float, float]:
        """Width of the part that touches the ground, and how far its middle is from the middle of the sprite (a
        trunk is rarely centred). Both in sprite widths."""
        h, w = self.image.shape[:2]
        wide = np.flatnonzero(self.image[int(h * .95):, :, 3].max(0) > 128)
        low = np.flatnonzero((self.image[-max(1, h // 25):, :, 3] > 110).any(0))
        return (float(np.ptp(wide) + 1) / w if len(wide) else .3), ((low[0] + low[-1]) / 2 / w - .5 if len(low) else 0.)


@dataclass(frozen=True, eq=False)
class Fit:
    """How a track wears a sprite: taller by `tall`, wider by `wide`, mirrored or not. uncovered: share of the old
    object that still shows and must be cleaned."""

    sprite: Sprite
    tall: float
    wide: float
    mirrored: bool
    uncovered: float


def choose(world: list[Sprite], concept: str, mask: np.ndarray, worn: list[int], seed: int) -> Fit:
    """The sprite of `concept` that best covers the old object: what it covers needs no background at all.

    worn: ids of the sprites already in the scene, which are avoided a little. seed: breaks near ties, always the
    same way for the same object.
    """
    scale = GRID / max(1, mask.shape[0])
    old = cv2.resize(mask.astype(np.uint8), (max(1, round(mask.shape[1] * scale)), GRID), interpolation=cv2.INTER_NEAREST) > 0
    rng, best = np.random.default_rng(seed), None
    for sprite in (s for s in world if s.concept == concept):
        for tall in (1., 1.12, 1.25, 1.4):
            for wide in (.9, 1., 1.15):
                for mirrored in (False, True):
                    h, w = round(GRID * tall), max(1, round(GRID * tall * wide / sprite.aspect))
                    new = cv2.resize(sprite.silhouette, (w, h), interpolation=cv2.INTER_AREA) > 110
                    new = new[:, ::-1] if mirrored else new
                    width = max(w, old.shape[1]) + 2
                    a, m = np.zeros((max(h, GRID), width), bool), np.zeros((max(h, GRID), width), bool)
                    x, y = (width - w) // 2, (width - old.shape[1]) // 2
                    a[-h:, x:x + w], m[-GRID:, y:y + old.shape[1]] = new, old
                    uncovered = (m & ~a).sum() / max(1, m.sum())
                    spill = min(3., (a & ~m).sum() / max(1, m.sum()))
                    cost = 2.5 * uncovered + .15 * spill + .5 * np.log(tall) + .4 * abs(np.log(wide)) \
                        + .35 * worn.count(sprite.id) + .1 * rng.random()
                    if best is None or cost < best[0]:
                        best = cost, Fit(sprite, tall, wide, mirrored, uncovered)
    if best is None:
        raise ValueError(f"the world has no sprite of {concept!r}, only {sorted({s.concept for s in world})}")
    return best[1]


# ------------------------------------------------------------------------------- making sprites


def crop(rgba: np.ndarray) -> np.ndarray:
    """Cut a float (h, w, 4) canvas, colours 0-255 and alpha 0-1, to what is visible."""
    rgba[..., :3] = np.clip(rgba[..., :3], 0, 255)
    ys, xs = np.nonzero(rgba[..., 3] > .05)
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _snap(alpha: np.ndarray, grey: np.ndarray, r: int = 4, eps: float = 2e-3) -> np.ndarray:
    """Guided filter (He et al. 2010): moves the edge of a rough mask onto the edges of the photo."""
    mean = lambda v: cv2.blur(v, (2 * r + 1, 2 * r + 1))
    mg, ma = mean(grey), mean(alpha)
    a = (mean(grey * alpha) - mg * ma) / (mean(grey * grey) - mg * mg + eps)
    return np.clip(mean(a) * grey + mean(ma - a * mg), 0, 1)


def cut_out(photo: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rough bool mask -> soft alpha and clean colours at the border (no halo of the old background)."""
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    m = (label == 1 + np.argmax(stats[1:, 4])).astype(np.uint8)                             # the largest piece
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    core = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=2).astype(np.float32)
    a = _snap(core, cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    a = np.clip((a - .25) / .6, 0, 1) * cv2.blur(m.astype(np.float32), (3, 3))
    return crop(np.dstack([smooth_fill(photo, a < .97).astype(np.float32), a.astype(np.float32)]))


def make_sprite(rgba: np.ndarray, concept: str, light: np.ndarray, world_light: np.ndarray, number: int) -> Sprite:
    """rgba: float canvas from `cut_out` or `grow`, seen under `light`; the sprite is moved to `world_light`."""
    colours = cv2.LUT(np.clip(rgba[..., :3], 0, 255).astype(np.uint8), light_table(light, world_light, colour=.25))
    a = rgba[..., 3]
    image = np.dstack([smooth_fill(colours, a < .5), (a * 255).astype(np.uint8)])
    shrink = min(1., TALLEST / image.shape[0])
    if shrink < 1:
        image = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    return Sprite(number, concept, image, world_light)


def make_world(photo: np.ndarray, grown: list[tuple[str, np.ndarray]], cutouts: list[tuple[str, np.ndarray, np.ndarray]]) -> list[Sprite]:
    """photo: the main reference (uint8 BGR), which sets the light. grown: (concept, canvas made from its own
    materials). cutouts: (concept, photo, bool mask) of things found in other photos."""
    light = scene_light(photo)
    raw = [(concept, canvas, light) for concept, canvas in grown]
    raw += [(concept, cut_out(p, m), scene_light(p)) for concept, p, m in cutouts]
    return [make_sprite(canvas, concept, own, light, k) for k, (concept, canvas, own) in enumerate(raw)]


def save_world(world: list[Sprite], path: Path) -> None:
    """One .npz with PNG images: small, and reading it runs no code."""
    path.parent.mkdir(parents=True, exist_ok=True)
    images = {f"image{s.id}": cv2.imencode(".png", s.image)[1] for s in world}
    np.savez(path, concepts=np.array([s.concept for s in world]), light=world[0].light, **images)


def load_world(path: Path) -> list[Sprite]:
    if not Path(path).exists():
        raise SystemExit(f"No world at {path}. Build one with scripts/build_world.py")
    with np.load(path) as z:
        return [Sprite(k, str(c), cv2.imdecode(z[f"image{k}"], cv2.IMREAD_UNCHANGED), z["light"]) for k, c in enumerate(z["concepts"])]
