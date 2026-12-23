"""Panoptic quality (Kirillov et al., 2019) over objects: how many are found, and how well they are cut out."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .instances import Instances

MATCH_IOU = 0.5             # above 0.5 a match is unique: two disjoint masks cannot both pass


class PQ:
    """Accumulates PQ = sum of the matches' IoU / (TP + FP / 2 + FN / 2), averaged over the classes.

    n_classes: semantic classes, background included. Without it the class is ignored, which measures
    the separation of objects alone (geometry), not their recognition.
    """

    def __init__(self, n_classes: int | None = None):
        classes = range(1, n_classes) if n_classes else [None]
        self.stats = {c: {"iou": 0.0, "tp": 0, "fp": 0, "fn": 0} for c in classes}

    def add(self, pred: Instances, truth: Instances) -> None:
        """One image: its predicted and its true (instance map, classes)."""
        for c, s in self.stats.items():
            pred_ids, true_ids = ([k for k in np.unique(inst) if k and c in (None, classes[k])]
                                  for inst, classes in (pred, truth))
            ious = list(self._matches(pred[0], pred_ids, truth[0], true_ids))
            s["iou"] += float(sum(ious))
            s["tp"] += len(ious)
            s["fp"] += len(pred_ids) - len(ious)
            s["fn"] += len(true_ids) - len(ious)

    @staticmethod
    def _matches(pred: np.ndarray, pred_ids: list[int], truth: np.ndarray, true_ids: list[int]) -> Iterator[float]:
        """The IoU of every matched pair, in the order of the true objects."""
        for t in true_ids:
            in_truth = truth == t
            for p in pred_ids:
                in_pred = pred == p
                overlap = (in_truth & in_pred).sum()
                iou = overlap / (in_truth | in_pred).sum()
                if iou > MATCH_IOU:
                    yield iou
                    break

    def value(self) -> float:
        """PQ in 0-1; classes that appear neither in the predictions nor in the truth are left out."""
        values = []
        for s in self.stats.values():
            weight = s["tp"] + 0.5 * s["fp"] + 0.5 * s["fn"]
            if weight > 0:
                values.append(s["iou"] / weight)
        return float(np.mean(values)) if values else 0.0


def panoptic_quality(preds: list[Instances], sem: np.ndarray, inst: np.ndarray, n_classes: int) -> tuple[float, float]:
    """(class-aware PQ, class-agnostic PQ) of the predictions against sem and inst, both (N, H, W) ints."""
    aware, agnostic = PQ(n_classes), PQ()
    for pred, s, t in zip(preds, sem, inst, strict=True):
        truth = t, {k: int(s[t == k][0]) for k in range(1, t.max() + 1)}
        aware.add(pred, truth)
        agnostic.add(pred, truth)
    return aware.value(), agnostic.value()
