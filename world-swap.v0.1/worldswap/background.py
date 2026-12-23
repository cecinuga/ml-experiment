"""The scene without its objects: a memory of the background, refreshed where the camera sees it.

What stood behind an object is usually visible a moment before or after. So the background is remembered, not
generated: a picture of it (`plate`) follows the camera and the exposure, and only pixels that nobody has ever
seen are guessed, once, and kept. That is why the holes do not flicker. No learned weights.
"""

from __future__ import annotations

import cv2
import numpy as np

from .fill import patch_fill, smooth_fill

NEVER, GUESSED, SEEN = 0, 1, 2      # what `Background.known` says about a pixel of the plate


def channel_range(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the largest and the smallest of the three channels."""
    a, b, c = cv2.split(x)
    return cv2.max(cv2.max(a, b), c), cv2.min(cv2.min(a, b), c)


def blend(target: np.ndarray, source: np.ndarray, alpha: np.ndarray) -> None:
    """target = source * alpha + target * (1 - alpha), 8 bits, in place. alpha: (H, W) uint8."""
    a = cv2.merge([alpha, alpha, alpha])
    target[...] = cv2.add(cv2.multiply(source, a, scale=1 / 255), cv2.multiply(target, 255 - a, scale=1 / 255))


class Background:
    """moving_camera: also follow the camera, at a few milliseconds per frame. sharp: guess with a copied patch
    (texture) instead of a smooth fill."""

    def __init__(self, fps: float, moving_camera: bool = False, sharp: bool = True):
        self.moving, self.sharp = moving_camera, sharp
        # frames a change must stay before it is believed: 1.5 seconds, at most what the uint8 counter holds safely
        self.patience = int(np.clip(1.5 * fps, 10, 100))
        self.plate: np.ndarray | None = None
        self.known = self.waiting = None                    # (H, W) uint8: see NEVER..SEEN; frames of disagreement
        self.gain = np.ones(3)
        self._last: tuple[np.ndarray, np.ndarray | None] | None = None      # grey half-size frame, mask of its background

    def follow_camera(self, frame: np.ndarray) -> np.ndarray | None:
        """Homography from the previous frame to this one, or None when the camera stood still. Estimated from
        corners of the background only (RANSAC drops the rest), and applied to the plate."""
        grey = cv2.cvtColor(cv2.resize(frame, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        motion = None if self._last is None else self._camera_motion(grey)
        self._last = (grey, None)
        if motion is None or self.plate is None:
            return motion
        size = frame.shape[1::-1]
        self.plate = cv2.warpPerspective(self.plate, motion, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        self.known, self.waiting = (cv2.warpPerspective(v, motion, size, flags=cv2.INTER_NEAREST) for v in (self.known, self.waiting))
        return motion

    def _camera_motion(self, grey: np.ndarray) -> np.ndarray | None:
        before, mask = self._last
        corners = cv2.goodFeaturesToTrack(before, 250, .01, 9, mask=mask)
        if corners is None or len(corners) < 12:
            return None
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, grey, corners, None, winSize=(15, 15), maxLevel=3)
        a, b = corners[ok[:, 0] > 0, 0] * 2 + .5, moved[ok[:, 0] > 0, 0] * 2 + .5
        if len(a) < 12 or np.median(np.abs(a - b)) <= .12:
            return None
        # 4 numbers (shift, turn, zoom) are steadier than 8 on smooth ground: use 8 only when they explain more
        four, fits4 = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        eight, fits8 = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
        if eight is not None and (four is None or fits8.sum() > 1.15 * fits4.sum()):
            return eight
        return None if four is None else np.vstack([four, [0, 0, 1]])

    def clean(self, frame: np.ndarray, hole: np.ndarray, boxes: list[np.ndarray]) -> np.ndarray:
        """The frame without its objects. hole: (H, W) bool, their pixels. boxes: where they are, to find the
        shadows they cast."""
        if self.plate is None:
            self.plate = frame.copy()
            self.known, self.waiting = np.zeros(hole.shape, np.uint8), np.zeros(hole.shape, np.uint8)
        self._follow_exposure(frame)
        hole = hole | self._cast_shadows(frame, hole, boxes)
        if self.moving:
            grey = self._last[0]
            small = cv2.resize(hole.astype(np.uint8), grey.shape[::-1], interpolation=cv2.INTER_NEAREST)
            self._last = (grey, 255 * (1 - small))
        self._remember(frame, ~hole)
        hole = hole | self._guess(hole & (self.known == NEVER))
        out = frame.copy()
        self._show_plate(out, hole)
        return out

    def _follow_exposure(self, frame: np.ndarray) -> None:
        """Auto-exposure moves the whole picture: move the memory with it (median ratio on a thumbnail). Also
        keeps the local ratio frame / memory where it looks like light, that is, equal in all channels."""
        height, width = frame.shape[:2]
        small = (max(8, width // 8), max(8, height // 8))
        f, p = (cv2.resize(v, small, interpolation=cv2.INTER_AREA).astype(np.float32) + 4 for v in (frame, self.plate))
        ratio = f / p
        g = np.median(ratio[::3, ::3], (0, 1))
        near = np.abs(ratio - g).max(2) < .06               # the median is quantized (1/135): average the pixels near it
        g = ratio[near].mean(0) if near.sum() > 50 else g
        ratio /= g
        # `gain` = exposure drift not yet written into the memory: rounding a 0.3% step to 8 bits would lose it
        self.gain = self.gain * g if self.moving else g
        if np.abs(self.gain - 1).max() > .02:
            table = np.clip(np.round(np.arange(256)[:, None] * self.gain), 0, 255).astype(np.uint8)
            self.plate = cv2.LUT(self.plate, table.reshape(256, 1, 3))
            self.gain = np.ones(3)
        high, low = channel_range(ratio)
        self._ratio, self._ratio_is_light = ratio, (high - low < .10) & (low > .8) & (high < 1.2)

    def _cast_shadows(self, frame: np.ndarray, hole: np.ndarray, boxes: list[np.ndarray]) -> np.ndarray:
        """Shadow of a removed object = near it, darker than the memory, by the same ratio in all channels."""
        height, width = hole.shape
        self._near = np.zeros((height // 4, width // 4), np.uint8)      # where an object may cast a shadow
        if not boxes:
            return np.zeros_like(hole)
        for x0, y0, x1, y1 in (b / 4 for b in boxes):
            px, py = .45 * (x1 - x0) + 2, .35 * (y1 - y0) + 2
            self._near[int(max(0, y0 - py / 2)):int(max(0, y1 + py)), int(max(0, x0 - px)):int(max(0, x1 + px))] = 1
        small, near = (width // 4, height // 4), self._near.copy()
        f, p = (cv2.resize(v, small, interpolation=cv2.INTER_AREA).astype(np.float32) + 4 for v in (frame, self.plate))
        high, low = channel_range(cv2.blur(f / p, (3, 3)))
        near &= cv2.resize(self.known, small, interpolation=cv2.INTER_NEAREST) > 0
        shadow = near & ((high + low < 1.8) & (high + low > .5) & (high - low < .14))
        shadow = cv2.dilate(shadow * np.uint8(255), np.ones((3, 3), np.uint8))                      # and its soft rim
        return cv2.resize(shadow, (width, height), interpolation=cv2.INTER_LINEAR) > 127

    def _remember(self, frame: np.ndarray, free: np.ndarray) -> None:
        """Write visible background into the plate.

        An object the segmenter missed must not be stored as background, so a value that disagrees with the
        memory replaces it only after it has stayed for `patience` frames. Close to an object nothing is
        updated: its shadow would leak in and leave a visible patch. A guess gets no free pass either, because
        the wobbling border of a mask lets slivers of the object through.
        """
        a, b, c = cv2.split(cv2.absdiff(frame, self.plate))
        differs = (cv2.blur(cv2.max(cv2.max(a, b), c), (3, 3)) > 14).astype(np.uint8)       # 14 absorbs a 2% drift
        self.waiting = cv2.multiply(cv2.add(self.waiting, differs), differs)
        self.waiting[~free] = 0
        far = cv2.resize(self._near, (free.shape[1], free.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
        agrees = differs == 0
        refresh = (self.waiting > self.patience) | (agrees if self.moving else False)       # repeated warping blurs
        write = free & (refresh & far | (self.known == NEVER) | (self.known == GUESSED) & agrees)
        cv2.copyTo(frame, write.astype(np.uint8), self.plate)
        self.known[write] = SEEN

    def _guess(self, todo: np.ndarray) -> np.ndarray:
        """Invent background nobody has seen yet, once per pixel: the guess is stored, so it cannot flicker.
        Returns the shadows of objects that never moved. They were invented too, so they must be painted over."""
        shadows = np.zeros_like(todo)
        if not todo.any():
            return shadows
        height, width = todo.shape
        count, label, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(todo.astype(np.uint8), np.ones((5, 5), np.uint8)))
        for j in range(1, count):
            x, y, w, h, _ = stats[j]
            p = int(1.3 * max(w, h)) + 12
            a, b, c, d = max(0, y - p), min(height, y + h + p), max(0, x - p), min(width, x + w + p)
            view = self.plate[a:b, c:d]
            hole = todo[a:b, c:d] & (label[a:b, c:d] == j)
            other = todo[a:b, c:d] & ~hole
            own, foreign = self._old_shadow(view, hole, other, p | 1)
            hole, shadows[a:b, c:d] = hole | own, shadows[a:b, c:d] | own
            other |= foreign
            filled = patch_fill(view, hole, ~other) if self.sharp else smooth_fill(view, hole | other)
            view[hole] = filled[hole]
        self.known[todo | shadows] = GUESSED
        return shadows

    @staticmethod
    def _old_shadow(view: np.ndarray, hole: np.ndarray, other: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Shadow = darker than the ground around it, by the same ratio in all channels. Returns the shadow of the
        object in `hole` and the shadows of others, which must not be copied into it."""
        soft = cv2.blur(view, (3, 3)).astype(np.float32) + 4
        dark = np.zeros_like(hole)
        for _ in range(2):                                  # twice: the second mean leaves the shadow itself out
            w = (~(hole | other | dark)).astype(np.float32)
            mean = cv2.blur(soft * w[..., None], (window, window)) / np.maximum(cv2.blur(w, (window, window)), 1e-3)[..., None]
            high, low = channel_range(soft / np.maximum(mean, 1))
            dark = (high < .93) & (high - low < .12) & ~hole & ~other
        own = _touching(dark, hole)
        return own, dark & (high < .82) & ~own

    def _show_plate(self, out: np.ndarray, hole: np.ndarray) -> None:
        """Paint the memory into the holes, lit like the pixels around each hole.

        The light ratio frame / memory is known outside a hole; the smooth fill carries it inside (a membrane, the
        cheap cousin of Poisson blending), so there is no seam.
        """
        count, label, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8))
        if count == 1:
            return
        height, width = hole.shape
        gh, gw = self._ratio.shape[:2]
        covered = cv2.resize(hole * np.uint8(255), (gw, gh), interpolation=cv2.INTER_AREA)
        covered = cv2.dilate(covered, np.ones((3, 3), np.uint8)) > 0
        light = np.clip(np.round(self._ratio * self.gain * 128), 0, 255).astype(np.uint8)
        light = smooth_fill(light, covered | ~self._ratio_is_light)
        for j in range(1, count):
            x, y, w, h, _ = stats[j]
            a, b, c, d = max(0, y - 4), min(height, y + h + 4), max(0, x - 4), min(width, x + w + 4)
            m = label[a:b, c:d] == j
            grow = np.array([[width / gw, 0, width / gw / 2 - .5 - c], [0, height / gh, height / gh / 2 - .5 - a]], np.float32)
            local = cv2.warpAffine(light, grow, (d - c, b - a), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            soft = cv2.blur((m * 255).astype(np.uint8), (7, 7))
            soft[m] = 255
            blend(out[a:b, c:d], cv2.multiply(self.plate[a:b, c:d], local, scale=1 / 128), soft)


def _touching(dark: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Dark blobs that touch the hole and end inside the window; one that runs out of it is scenery."""
    _, label, _, _ = cv2.connectedComponentsWithStats((dark | hole).astype(np.uint8))
    out = np.zeros_like(dark)
    for j in np.unique(label[hole]):
        blob = (label == j) & dark
        if j and blob.any():
            y, x = np.flatnonzero(blob.any(1)), np.flatnonzero(blob.any(0))
            inside = y[0] > 0 and x[0] > 0 and y[-1] < blob.shape[0] - 1 and x[-1] < blob.shape[1] - 1
            if inside and blob.sum() < 1.5 * hole.sum():
                out |= blob
    if not out.any():
        return out
    return cv2.dilate(out.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~hole       # the soft rim too
