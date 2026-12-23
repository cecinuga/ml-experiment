"""From the network's raw output to a list of objects with masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .model import PROTO_STRIDE, Raw, Segmenter


@dataclass
class Detections:
    """D objects of one image, best first. boxes are pixels of the network's input."""

    boxes: np.ndarray       # (D, 4) float32 x0, y0, x1, y1
    labels: np.ndarray      # (D,) int64
    scores: np.ndarray      # (D,) float32
    masks: np.ndarray       # (D, h, w) float32 logits at the prototypes' stride; the mask is where they are > 0


def suppress(boxes: np.ndarray, iou: float, limit: int) -> list[int]:
    """Greedy non-maximum suppression. boxes: (N, 4), best first. Returns at most `limit` kept indices."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    alive, kept = np.ones(len(boxes), bool), []
    while len(kept) < limit and alive.any():
        i = int(alive.argmax())
        kept.append(i)
        side = np.minimum(boxes[i, 2:], boxes[:, 2:]) - np.maximum(boxes[i, :2], boxes[:, :2])
        inter = side.clip(0).prod(1)
        alive &= inter <= iou * (area[i] + area - inter)
        alive[i] = False
    return kept


@torch.inference_mode()
def detect(model: Segmenter, raw: Raw, confidence: float, iou: float = 0.6, limit: int = 100, per_class: bool = False,
           candidates: int = 1000) -> list[Detections]:
    """Objects of every image of the batch. per_class: boxes of different classes never suppress each other,
    as detection benchmarks expect; the video needs the opposite, one replacement per thing."""
    best, labels = raw.scores.float().max(-1)
    scores, boxes = best.sigmoid(), model.decode_boxes(raw) * raw.strides[:, None]
    out = []
    for b in range(len(scores)):
        order = scores[b].topk(min(candidates, scores.shape[1])).indices
        order = order[scores[b, order] > confidence]
        box, label = boxes[b, order].cpu().numpy(), labels[b, order].cpu().numpy()
        apart = label[:, None] * (np.abs(box).max(initial=0) * 2 + 1) if per_class else 0
        kept = suppress(box + apart, iou, limit)
        order = order[torch.tensor(kept, dtype=torch.long, device=order.device)]
        masks = torch.einsum("dk,khw->dhw", raw.coefs[b, order].float(), raw.protos[b].float())
        out.append(Detections(box[kept], label[kept], scores[b, order].cpu().numpy(), masks.cpu().numpy()))
    return out


def crop_masks(d: Detections) -> np.ndarray:
    """(D, h, w) bool masks at the prototypes' stride, cut to their boxes."""
    masks = d.masks > 0
    ys, xs = np.arange(masks.shape[1]) + .5, np.arange(masks.shape[2]) + .5
    x0, y0, x1, y1 = (d.boxes / PROTO_STRIDE).T[:, :, None]
    return masks & ((ys > y0) & (ys < y1))[:, :, None] & ((xs > x0) & (xs < x1))[:, None]


@dataclass
class Instance:
    """One object of a video frame."""

    name: str
    score: float
    box: tuple[int, int, int, int]      # x0, y0, x1, y1 in frame pixels
    mask: np.ndarray                    # bool, the size of the box


def to_instances(d: Detections, names: tuple[str, ...], scale: float, size: tuple[int, int]) -> list[Instance]:
    """Move detections to a frame of `size` (height, width) that was shrunk by `scale` for the network. The mask
    logits are interpolated before the threshold, which draws smooth outlines from a coarse map."""
    height, width = size
    found = []
    for box, label, score, logits in zip(d.boxes / scale, d.labels, d.scores, d.masks):
        x0, y0 = np.floor(box[:2].clip(0)).astype(int)
        x1, y1 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        f = PROTO_STRIDE / scale                                        # frame pixels per prototype cell
        m = np.array([[f, 0, .5 * f - .5 - x0], [0, f, .5 * f - .5 - y0]], np.float32)
        mask = cv2.warpAffine(logits, m, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0
        if mask.sum() > 20:
            found.append(Instance(names[label], float(score), (int(x0), int(y0), x1, y1), mask))
    return found
