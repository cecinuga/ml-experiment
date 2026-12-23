"""Mask average precision, the usual score of instance segmentation, for labels that are not complete.

The definition is COCO's: detections are matched to objects greedily, best score first; precision is read at
101 recall levels; AP averages the thresholds IoU 0.50, 0.55 ... 0.95. Two things differ, and make the number
useful for watching a run but not comparable with a leaderboard: masks are compared at the prototypes' stride,
and a detection of a class nobody looked for in that photo is not a mistake (LVIS labels).
"""

from __future__ import annotations

import numpy as np

THRESHOLDS = np.linspace(.5, .95, 10)
RECALLS = np.linspace(0, 1, 101)
START_RANGE = (.15, .4)     # a class with ten validation objects can "prefer" 0.04 or 0.79 by luck


def match(iou: np.ndarray) -> np.ndarray:
    """iou: (D, G), detections best first. Returns (10, D) bool: matched to a free object at each threshold."""
    hit = np.zeros((len(THRESHOLDS), len(iou)), bool)
    if not iou.size:
        return hit
    for t, threshold in enumerate(THRESHOLDS):
        free = np.ones(iou.shape[1], bool)
        for d in np.flatnonzero(iou.max(1) >= threshold):
            g = int(np.argmax(iou[d] * free))
            if free[g] and iou[d, g] >= threshold:
                free[g], hit[t, d] = False, True
    return hit


class MaskAP:
    """Collects one photo at a time; `result()` gives the scores."""

    def __init__(self, classes: int):
        self.scores: list[list[np.ndarray]] = [[] for _ in range(classes)]
        self.hits: list[list[np.ndarray]] = [[] for _ in range(classes)]
        self.objects = np.zeros(classes, int)

    def add(self, masks: np.ndarray, labels: np.ndarray, scores: np.ndarray, true_masks: np.ndarray, true_labels: np.ndarray,
            checked: np.ndarray, excused: np.ndarray) -> None:
        """masks: (D, h, w) bool, best first; true_masks: (G, h, w) bool; checked: (C,) bool, the photo was searched
        for the class; excused: (D,) bool, a miss here is not a mistake (it lies in a crowd)."""
        a, b = (m.reshape(len(m), m.shape[1] * m.shape[2]).astype(np.float32) for m in (masks, true_masks))
        inter = a @ b.T
        iou = inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - inter, 1)
        self.objects += np.bincount(true_labels, minlength=len(self.objects))
        for c in np.union1d(labels, true_labels).astype(int):
            d, g = np.flatnonzero(labels == c), np.flatnonzero(true_labels == c)
            hit = match(iou[np.ix_(d, g)])
            miss_counts = np.ones(len(d), bool) & checked[c] & ~excused[d]
            self.scores[c].append(scores[d])
            self.hits[c].append(np.where(hit, 1, np.where(miss_counts, 0, -1)).astype(np.int8))    # -1 = leave out

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        """(C,) AP averaged over the thresholds and (C,) AP at IoU 0.5; NaN for classes without objects."""
        table = np.full((len(self.objects), len(THRESHOLDS)), np.nan)
        for c, count in enumerate(self.objects):
            if count == 0:
                continue
            if not self.scores[c]:
                table[c] = 0
                continue
            order = np.argsort(-np.concatenate(self.scores[c]), kind="stable")
            hits = np.concatenate(self.hits[c], 1)[:, order]
            for t, row in enumerate(hits):
                table[c, t] = average_precision(row[row >= 0], count)
        return table.mean(1), table[:, 0]


    def start_scores(self) -> np.ndarray:
        """(C,) the score above which detections of a class are worth believing: the one with the best F0.5 at IoU
        0.5, kept in START_RANGE. F0.5 counts a thing made up as four things missed: in a video, a tree growing out of
        a painted line is worse than a lamp that stays a lamp.

        Classes need different ones. The network learns to answer with the overlap it expects, so a car may say 0.8,
        and a pole four pixels wide, where one pixel of error halves the overlap, says 0.3 at its best."""
        best = np.full(len(self.objects), START_RANGE[1])
        for c, count in enumerate(self.objects):
            if not count or not self.scores[c]:
                continue
            scores, hits = np.concatenate(self.scores[c]), np.concatenate(self.hits[c], 1)[0]
            order = np.argsort(-scores, kind="stable")
            order = order[hits[order] >= 0]
            right = np.cumsum(hits[order])
            if len(right) and right[-1]:
                best[c] = scores[order][np.argmax(right / (np.arange(1, len(right) + 1) + count / 4))]
        return best.clip(*START_RANGE)


def average_precision(hits: np.ndarray, objects: int) -> float:
    """hits: 1 = right, 0 = wrong, best score first. Precision is made decreasing, then read at 101 recalls."""
    if not len(hits):
        return 0.
    right = np.cumsum(hits)
    precision = np.maximum.accumulate((right / np.arange(1, len(hits) + 1))[::-1])[::-1]
    at = np.searchsorted(right / objects, RECALLS, side="left")
    return float(np.where(at < len(hits), precision[np.minimum(at, len(hits) - 1)], 0).mean())
