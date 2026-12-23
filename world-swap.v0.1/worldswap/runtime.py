"""Replace every segmented object of a video by its counterpart in a reference world.

    instances -> tracks -> clean background -> place sprites -> relight -> composite

Decisions are taken once per world (which concept replaces which class) and once per object (which sprite it
wears). A frame only moves things, which is what keeps it fast and free of flicker. Everything here has zero
learned weights.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .background import Background, blend
from .classes import CONCEPTS, SCENE, Role
from .light import light_table, scene_light
from .postprocess import Instance
from .sprites import Fit, Sprite, choose
from .tracks import ObjectTracker, Track

UNKNOWN = Role(1., 1.)
LIGHT_SPEED = .05       # share of the new light measurement that enters the average, per frame
UNDECIDED = .5          # seconds during which a track may still change its mind about what it is


def role_distance(a: Role, b: Role) -> float:
    return (np.log(a.height / b.height) ** 2 + .6 * np.log(a.aspect / b.aspect) ** 2
            + 1.5 * (a.moves != b.moves) + .7 * (a.alive != b.alive))


def world_map(names: tuple[str, ...], concepts: list[str], overrides: dict[str, str] | None = None) -> dict[str, str]:
    """One dictionary for the whole world, {scene class: world concept}: each class takes the concept whose role
    (size, shape, moves, alive) is nearest. overrides: pairs decided by hand."""
    nearest = lambda name: min(concepts, key=lambda c: role_distance(SCENE.get(name, UNKNOWN), CONCEPTS[c]))
    return {name: nearest(name) for name in names} | (overrides or {})


class WorldSwap:
    """Call it with every frame of one video, in order.

    world: sprites from `sprites.load_world`. fps: of the video. overrides: {class: concept} pairs decided by hand.
    moving_camera: also follow the camera. sun: (x, y, strength 0-1) of a cast shadow, in sprite heights; None = only
    contact shadows. tint: 0-1, how far the whole picture moves towards the light of the world. start_scores: {class: score
    from which a detection may start an object}, from `checkpoint.load_start_scores`.
    """

    def __init__(self, world: list[Sprite], names: tuple[str, ...], fps: float = 30., overrides: dict[str, str] | None = None,
                 moving_camera: bool = False, sun: tuple[float, float, float] | None = None, tint: float = 0.,
                 start_scores: dict[str, float] | None = None):
        self.world, self.fps, self.sun, self.tint, self.moving = world, fps, sun, tint, moving_camera
        self.concepts = sorted({s.concept for s in world})
        self.map = world_map(names, self.concepts, overrides)
        self.objects, self.background = ObjectTracker(fps, start_scores), Background(fps, moving_camera)
        self.light: np.ndarray | None = None
        self.milliseconds: dict[str, float] = {}            # of the last frame, per stage

    def __call__(self, frame: np.ndarray, instances: list[Instance]) -> np.ndarray:
        """frame: (H, W, 3) uint8 BGR, left untouched. Returns the new frame."""
        height, width = frame.shape[:2]
        clock = _Clock()
        if self.moving:
            motion = self.background.follow_camera(frame)
            if motion is not None:
                self.objects.move_camera(motion)
            clock.lap("camera")
        measured, shapes = self.objects.update(instances, height, width)
        self._dress(measured)
        clock.lap("track and choose")
        out = self.background.clean(frame, hole_mask(shapes, height, width), [t.box for t in self.objects.shown])
        clock.lap("clean background")
        now = scene_light(out)
        self.light = now if self.light is None else self.light + LIGHT_SPEED * (now - self.light)
        if self.tint > 0:
            out = cv2.LUT(out, light_table(self.light, self.world[0].light, self.tint, self.tint, self.tint))
        table = light_table(self.world[0].light, self.light)
        for t in sorted(self.objects.shown, key=lambda t: t.pose[1]):      # painter's order: far feet first
            self._draw(out, t, table)
        clock.lap("place and relight")
        self.milliseconds = clock.laps
        return out

    def _dress(self, measured: list[Track]) -> None:
        """Give a sprite to every new track, and another one to a young track that turned out to be something else."""
        for t in measured:
            if t.name not in self.map:
                self.map |= world_map((t.name,), self.concepts)
            concept = self.map[t.name]
            if t.fit is None or (t.age < UNDECIDED * self.fps and concept != t.fit.sprite.concept):
                worn = [o.fit.sprite.id for o in self.objects.tracks if o.fit is not None and o is not t]
                t.fit = choose(self.world, concept, t.last_mask, worn, t.id)

    def _draw(self, out: np.ndarray, t: Track, table: np.ndarray) -> None:
        """Paint one sprite, with sub-pixel position, from the mip level that fits its size."""
        height, width = out.shape[:2]
        (x, y, log_h, _), fit = t.pose, t.fit
        h = np.exp(log_h) * fit.tall
        w = h * fit.wide / fit.sprite.aspect
        self._draw_shadow(out, x, y, w, h, fit)
        a, b = max(0, int(np.floor(y - h)) - 1), min(height, int(np.ceil(y)) + 2)
        c, d = max(0, int(np.floor(x - w / 2)) - 1), min(width, int(np.ceil(x + w / 2)) + 2)
        if a >= b or c >= d:
            return
        mips = fit.sprite.mips
        level = int(np.floor(np.log2(max(1., mips[0].shape[0] / h))))
        image = mips[min(len(mips) - 1, max(0, level))]
        sy, sx = h / image.shape[0], w / image.shape[1]
        m = np.array([[-sx if fit.mirrored else sx, 0, (x + w / 2 if fit.mirrored else x - w / 2) - c], [0, sy, y - h - a]], np.float32)
        patch = cv2.warpAffine(image, m, (d - c, b - a), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        blend(out[a:b, c:d], cv2.LUT(patch[..., :3], table), patch[..., 3])

    def _draw_shadow(self, out: np.ndarray, x: float, y: float, w: float, h: float, fit: Fit) -> None:
        """Soft dark ellipses: one where the sprite touches the ground and, if there is a sun, one beside it."""
        height, width = out.shape[:2]
        touch, offset = fit.sprite.foot
        x += offset * w * (-1 if fit.mirrored else 1)
        ellipses = [(x, y - .02 * h, touch * w * .75 + 2, max(2., touch * w * .22), .55)]
        if self.sun is not None:
            ellipses.append((x + self.sun[0] * h * .5, y + self.sun[1] * h * .15, w * .5, max(3., h * .10), self.sun[2]))
        for cx, cy, rx, ry, strength in ellipses:
            a, b = int(max(0, cy - 2 * ry)), int(min(height, cy + 2 * ry + 1))
            c, d = int(max(0, cx - 2 * rx)), int(min(width, cx + 2 * rx + 1))
            if a >= b or c >= d:
                continue
            yy, xx = ((np.arange(a, b) - cy) / ry)[:, None] ** 2, ((np.arange(c, d) - cx) / rx)[None] ** 2
            g = (255 * (1 - strength * np.exp(-1.2 * (xx + yy)))).astype(np.uint8)
            out[a:b, c:d] = cv2.multiply(out[a:b, c:d], cv2.merge([g, g, g]), scale=1 / 255)


def hole_mask(shapes: list[tuple[np.ndarray, int, int]], height: int, width: int) -> np.ndarray:
    """(H, W) bool: everything that has to be repainted. Each shape grows by 3 px plus 3% of its size, and
    further down than sideways, to take the contact shadow with it."""
    hole = np.zeros((height, width), np.uint8)
    for mask, x0, y0 in shapes:
        h, w = mask.shape
        r = int(round(3 + .03 * max(h, w)))
        m = cv2.copyMakeBorder(mask.astype(np.uint8), r, 2 * r, r, r, cv2.BORDER_CONSTANT, value=0)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        m[r:] |= m[:-r].copy()
        a, b, c, d = max(0, y0 - r), min(height, y0 + h + 2 * r), max(0, x0 - r), min(width, x0 + w + r)
        if a < b and c < d:
            hole[a:b, c:d] |= m[a - y0 + r:b - y0 + r, c - x0 + r:d - x0 + r]
    return hole > 0


class _Clock:
    def __init__(self):
        self.laps, self._last = {}, time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.laps[name], self._last = (now - self._last) * 1e3, now
