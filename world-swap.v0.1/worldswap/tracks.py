"""Objects that keep their identity, size and place from frame to frame. No learned weights.

A segmenter answers each frame on its own: boxes shake by a pixel or two, an object disappears for a frame,
a half-hidden car looks like a short one. The replacement must show none of that, so an object here is a
state that measurements correct, not a detection.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .postprocess import Instance

COAST = 8               # frames an object survives without being detected
PROOF = 0.4             # an object is shown when the scores of its detections add up to this: one sure answer, or a few unsure ones
START = 0.4             # score that may start an object, for classes without a measured one
KEEP = 0.4              # share of that score which is enough to continue an object: two thresholds, as in Canny's edges
SAME = 0.15             # least box overlap (IoU) between a track and its next detection


class OneEuro:
    """Low-pass filter whose cut-off follows the speed (Casiez et al. 2012): heavy smoothing when still, so no
    jitter; light smoothing when fast, so no lag."""

    def __init__(self, x: np.ndarray, fps: float, f0: float = 0.6, beta: float = 0.35):
        self.x, self.dx, self.f0, self.beta, self.dt = np.asarray(x, float), np.zeros(len(x)), f0, beta, 1 / fps

    def __call__(self, z: np.ndarray, scale: np.ndarray) -> None:
        """z: new measurement. scale: size of one unit of motion per component, which makes speeds comparable."""
        gain = lambda f: 1 / (1 + 1 / (2 * np.pi * f * self.dt))
        self.dx += gain(1.) * ((z - self.x) / self.dt - self.dx)
        self.x = self.x + gain(self.f0 + self.beta * np.abs(self.dx) / scale) * (z - self.x)


class Track:
    """One object. The pose is (x of the centre, y of the foot, log height, log width) of the whole object, also
    while a part of it is hidden."""

    def __init__(self, number: int, name: str, box: np.ndarray, pose: np.ndarray, mask: np.ndarray, fps: float):
        self.id, self.name, self.box, self.filter = number, name, box, OneEuro(pose, fps)
        self.missed, self.age, self.votes = 0, 0, {}
        self.velocity = np.zeros(2)
        self.outline = mask.astype(np.float32)      # running average of the mask, 0-1, see `remember`
        self.last_mask = mask                       # as detected last
        self.fit = None                             # the sprite it wears, chosen once (sprites.Fit)
        self.proof = 0.                             # sum of its scores, without those too low to start an object; see PROOF

    @property
    def pose(self) -> np.ndarray:
        return self.filter.x

    def vote(self, instance: Instance) -> None:
        """The class is the one with the most votes over time, each weighted by score and size."""
        self.votes[instance.name] = self.votes.get(instance.name, 0) + instance.score * instance.mask.sum() ** .5
        self.name = max(self.votes, key=self.votes.get)

    def remember(self, mask: np.ndarray) -> None:
        """Average the masks, aligned at the middle of the foot: thin parts that the segmenter drops now and then
        (the arm of a lamp) stay in the hole that will be cleaned."""
        (h, w), (oh, ow) = mask.shape, self.outline.shape
        if abs(h / oh - 1) > .25 or abs(w / ow - 1) > .25:
            self.outline = mask.astype(np.float32)
            return
        height, width = max(h, oh), max(w, ow)
        new, old = np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
        x, ox = (width - w) // 2, (width - ow) // 2
        new[height - h:, x:x + w], old[height - oh:, ox:ox + ow] = mask, self.outline
        old += .2 * (new - old)
        ys, xs = np.flatnonzero(old.max(1) > .1), np.flatnonzero(old.max(0) > .1)
        self.outline = old[ys[0]:, xs[0]:xs[-1] + 1] if len(ys) and len(xs) else mask.astype(np.float32)

    def silhouette(self) -> tuple[np.ndarray, int, int]:
        """(mask, x0, y0) in frame pixels."""
        mask = self.outline > .3
        x = (self.box[0] + self.box[2]) / 2
        return mask, int(round(x - mask.shape[1] / 2)), int(round(self.box[3])) - mask.shape[0]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, M) overlaps of boxes (N, 4) and (M, 4)."""
    inter = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    area = lambda v: (v[:, 2] - v[:, 0]) * (v[:, 3] - v[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-6)


def nested(boxes: np.ndarray) -> np.ndarray:
    """(N,) bool: inside a much bigger box and well above its foot. A driver behind the windscreen belongs to the
    car and gets no replacement of their own."""
    out = np.zeros(len(boxes), bool)
    for j, (x0, y0, x1, y1) in enumerate(boxes):
        size = (x1 - x0) * (y1 - y0)
        for u0, v0, u1, v1 in np.delete(boxes, j, 0):
            inter = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
            out[j] |= inter > .85 * size and (u1 - u0) * (v1 - v0) > 2.5 * size and y1 < v1 - .15 * (v1 - v0)
    return out


def cut_sides(instances: list[Instance], height: int, width: int) -> list[list[bool]]:
    """For every object, which sides of its box (left, top, right, bottom) are not real edges: on the border of the
    frame, or hidden behind another object. Works on a map four times smaller than the frame."""
    q = 4
    owner = np.zeros((height // q + 2, width // q + 2), np.uint8)
    for n, i in enumerate(instances, 1):
        x0, y0, x1, y1 = i.box
        small = cv2.resize(i.mask.astype(np.uint8), (max(1, (x1 - x0) // q), max(1, (y1 - y0) // q)), interpolation=cv2.INTER_NEAREST)
        view = owner[y0 // q:y0 // q + small.shape[0], x0 // q:x0 // q + small.shape[1]]
        view[small[:view.shape[0], :view.shape[1]] > 0] = min(n, 255)
    out = []
    for n, i in enumerate(instances, 1):
        (x0, y0, x1, y1), m = i.box, i.mask
        cut = [x0 <= 2, y0 <= 2, x1 >= width - 3, y1 >= height - 3]
        sides = ((m[:, :3].any(1), x0, -1), (m[:3].any(0), y0, -1), (m[:, -3:].any(1), x1, 1), (m[-3:].any(0), y1, 1))
        for k, (edge, at, step) in enumerate(sides):
            along = np.flatnonzero(edge)
            touched = np.zeros(len(along), bool)
            for far in (3, 8):                      # look just outside this side: is another object there?
                a = at + step * far
                if cut[k] or len(along) == 0 or a < 0 or a >= (width, height)[k % 2]:
                    continue
                seen = owner[(along + y0) // q, a // q] if k % 2 == 0 else owner[a // q, (along + x0) // q]
                touched |= (seen > 0) & (seen != n)
            cut[k] = cut[k] or bool(len(along) and touched.mean() > .4)
        out.append(cut)
    return out


class ObjectTracker:
    """Matches detections to tracks and keeps the usual size of every class, to complete objects seen in part."""

    def __init__(self, fps: float, start_scores: dict[str, float] | None = None):
        """start_scores: {class: score that may start an object}; START for the others."""
        self.fps, self.tracks, self.next_id, self.start_scores = fps, [], 0, start_scores or {}
        self.usual_size: dict[str, np.ndarray] = {}         # class name -> height, width in pixels

    @property
    def shown(self) -> list[Track]:
        """The objects there is enough proof of. The others are followed, but nothing in the picture changes yet."""
        return [t for t in self.tracks if t.proof >= PROOF]

    def _start_score(self, name: str) -> float:
        return self.start_scores.get(name, START)

    def _pose(self, known: np.ndarray | None, name: str, box: np.ndarray, cut: list[bool]) -> np.ndarray:
        """Pose of the whole object from a box that may show only a part of it. known: the pose so far."""
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        size = np.exp(known[2:]) if known is not None else self.usual_size.get(name)
        if any(cut) and size is not None:
            h = max(h, size[0]) if cut[1] or cut[3] else h
            w = max(w, size[1]) if cut[0] or cut[2] else w
        elif not any(cut):
            usual = self.usual_size.get(name)
            self.usual_size[name] = np.array([h, w], float) if usual is None else .9 * usual + .1 * np.array([h, w])
        x = x1 - w / 2 if cut[0] and not cut[2] else x0 + w / 2
        foot = y0 + h if cut[3] and not cut[1] else y1
        return np.array([x, foot, np.log(h), np.log(w)])

    def _match(self, boxes: np.ndarray, inner: np.ndarray) -> dict[int, Track]:
        """{index of a detection: its track}, the pairing with the largest total overlap."""
        if not self.tracks or not len(boxes):
            return {}
        cost = 1 - box_iou(np.array([t.box + np.tile(t.velocity, 2) for t in self.tracks]), boxes)
        cost[:, inner] = 1
        return {int(b): self.tracks[a] for a, b in zip(*linear_sum_assignment(cost)) if cost[a, b] < 1 - SAME}

    def update(self, instances: list[Instance], height: int, width: int) -> tuple[list[Track], list[tuple[np.ndarray, int, int]]]:
        """One frame of detections. Returns the shown tracks that were measured in it, and the shapes (mask, x0, y0)
        that have to disappear from the frame: the outlines of shown tracks, the raw masks behind them, and parts of
        them. Whatever is not shown stays in the picture, because nothing would take its place."""
        instances = [i for i in instances if i.score >= KEEP * self._start_score(i.name)]
        cuts, boxes = cut_sides(instances, height, width), np.array([i.box for i in instances], float).reshape(-1, 4)
        inner = nested(boxes)
        matched, parts, measured = self._match(boxes, inner), [], []
        for j, instance in enumerate(instances):
            t, box = matched.get(j), boxes[j]
            if t is None:
                if inner[j]:
                    parts.append(j)
                if inner[j] or instance.score < self._start_score(instance.name):
                    continue
                t = Track(self.next_id, instance.name, box, self._pose(None, instance.name, box, cuts[j]), instance.mask, self.fps)
                self.next_id += 1
                self.tracks.append(t)
                t.vote(instance)
            else:
                move = box - t.box
                t.velocity = .6 * t.velocity + .4 * (move[:2] + move[2:]) / 2
                t.box = box
                t.remember(instance.mask)
                t.vote(instance)
                t.last_mask = instance.mask
                size = np.exp(t.pose[2])
                t.filter(self._pose(t.pose, t.name, box, cuts[j]), np.array([size, size, 2., 2.]))
            t.missed, t.age = 0, t.age + 1
            t.proof += instance.score * (instance.score >= self._start_score(instance.name))
            measured.append(t)
        for t in self.tracks:
            if t not in measured:                           # the segmenter missed it: let it coast
                t.missed += 1
                t.box = t.box + np.tile(t.velocity, 2)
                t.pose[:2] += t.velocity
        self.tracks = [t for t in self.tracks if t.missed <= COAST and t.box[2] > 0 and t.box[3] > 0
                       and t.box[0] < width and t.box[1] < height]
        now = [t for t in measured if t.proof >= PROOF]
        around = np.array([t.box for t in self.shown]).reshape(-1, 4)
        shapes = [t.silhouette() for t in self.shown] + [(t.last_mask, *(int(v) for v in t.box[:2])) for t in now]
        for j in parts:                                     # the driver goes only if the car goes
            if nested(np.vstack([around, boxes[j]]))[-1]:
                shapes.append((instances[j].mask, *instances[j].box[:2]))
        return now, shapes

    def move_camera(self, homography: np.ndarray) -> None:
        """Carry all tracks along with the background, so that the filter only sees the object's own motion."""
        for t in self.tracks:
            points = np.array([[t.pose[:2], t.pose[:2] - [0, 10], t.box[:2], t.box[2:]]], np.float32)
            foot, up, low, high = cv2.perspectiveTransform(points, homography)[0].astype(float)
            t.pose[:2] = foot
            t.pose[2:] += np.log(np.hypot(*(foot - up)) / 10)
            t.box = np.concatenate([low, high])
