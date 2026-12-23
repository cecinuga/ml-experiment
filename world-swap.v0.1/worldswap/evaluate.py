"""Score a segmenter on a pack of photos, and draw what it sees."""

from __future__ import annotations

import copy

import cv2
import numpy as np
import torch

from .data import Batch, Pack, eval_batches
from .metrics import MaskAP
from .model import Segmenter, fuse
from .postprocess import Detections, crop_masks, detect


def inference_copy(model: Segmenter) -> Segmenter:
    """A fused, frozen copy: faster, and the model being trained is left alone."""
    return fuse(copy.deepcopy(model).eval()).requires_grad_(False)


def _run(model: Segmenter, batch: Batch, device: torch.device, dtype: torch.dtype | None, **options) -> list[Detections]:
    images = batch.images.to(device, memory_format=torch.channels_last).float() / 255
    with torch.inference_mode(), torch.autocast(device.type, dtype, enabled=dtype is not None):
        raw = model(images)
    return detect(model, raw, **options)


def _excused(d: Detections, ignore: np.ndarray) -> np.ndarray:
    """(D,) bool: at least half of the box lies in a region of its class marked "some, uncounted"."""
    out = np.zeros(len(d.boxes), bool)
    for cls, *region in ignore:
        side = np.minimum(d.boxes[:, 2:], region[2:]) - np.maximum(d.boxes[:, :2], region[:2])
        area = (d.boxes[:, 2:] - d.boxes[:, :2]).prod(1)
        out |= (d.labels == cls) & (side.clip(0).prod(1) >= .5 * area)
    return out


def score(model: Segmenter, pack: Pack, size: int, batch: int, confidence: float, device: torch.device,
          dtype: torch.dtype | None) -> MaskAP:
    """Run the model on every photo and compare its masks with the labels."""
    model, result = inference_copy(model), MaskAP(len(pack.names))
    for b in eval_batches(pack, size, batch):
        photo, labels, slots = b.photo.numpy(), b.labels.numpy(), b.slot.numpy()
        for n, d in enumerate(_run(model, b, device, dtype, confidence=confidence, per_class=True)):
            mine = photo == n
            true = b.maps[n].numpy()[None] == slots[mine][:, None, None]
            ignore = b.ignore[b.ignore[:, 0] == n, 1:].numpy()
            result.add(crop_masks(d), d.labels, d.scores, true, labels[mine], b.checked[n, 0].numpy(), _excused(d, ignore))
    return result


def summary(result: MaskAP, names: tuple[str, ...]) -> dict[str, float]:
    """{"ap": mean over classes, "ap50": the same at IoU 0.5, "ap50/<class>": ...}, see `metrics.py`."""
    ap, ap50 = result.result()
    out = {"ap": float(np.nanmean(ap)), "ap50": float(np.nanmean(ap50))}
    return out | {f"ap50/{name}": float(v) for name, v in zip(names, ap50) if np.isfinite(v)}


def busy_photos(pack: Pack, count: int) -> np.ndarray:
    """`count` photos spread over the third of the pack with the most kinds of objects: worth looking at."""
    kinds = np.array([len(np.unique(pack.object_classes(i))) for i in range(len(pack))])
    ranked = np.argsort(-kinds, kind="stable")[:max(count, len(pack) // 3)]
    return ranked[np.linspace(0, len(ranked) - 1, min(count, len(ranked))).astype(int)]


def draw(image: np.ndarray, masks: np.ndarray, labels: np.ndarray, boxes: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """image: (H, W, 3) uint8 RGB; masks: (D, h, w) bool. One colour per class."""
    out, colours = image.copy(), np.random.default_rng(4).integers(70, 256, (len(names), 3))
    for m, c in zip(masks, labels):
        full = cv2.resize(m.astype(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0
        out[full] = (.45 * out[full] + .55 * colours[c]).astype(np.uint8)
    for (x0, y0, x1, y1), c in zip(boxes.astype(int), labels):
        cv2.rectangle(out, (x0, y0), (x1, y1), colours[c].tolist(), 1)
        cv2.putText(out, names[c], (x0 + 1, max(9, y0 - 2)), cv2.FONT_HERSHEY_SIMPLEX, .33, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def preview(model: Segmenter, pack: Pack, photos: np.ndarray, size: int, device: torch.device, dtype: torch.dtype | None) -> np.ndarray:
    """Contact sheet, two rows per four photos: the labels above, what the model finds below."""
    model, labelled, found = inference_copy(model), [], []
    for i in photos:
        b = next(eval_batches(pack, size, 1, np.array([i])))
        image, d = b.images[0].permute(1, 2, 0).numpy(), _run(model, b, device, dtype, confidence=.25)[0]
        true = b.maps[0].numpy()[None] == b.slot.numpy()[:, None, None]
        labelled.append(draw(image, true, b.labels.numpy(), b.boxes.numpy(), pack.names))
        found.append(draw(image, crop_masks(d), d.labels, d.boxes, pack.names))
    return np.vstack([contact_sheet(tiles[j:j + 4], size) for j in range(0, len(photos), 4) for tiles in (labelled, found)])


def contact_sheet(images: list[np.ndarray], side: int) -> np.ndarray:
    """Images on dark tiles, `side` wide and three quarters as tall, four per row; the last row is filled up."""
    tiles = [_fit(image, side) for image in images]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    return np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles), 4)])


def _fit(image: np.ndarray, side: int) -> np.ndarray:
    """Centre the image on a dark tile, `side` wide and three quarters as tall."""
    h, w = side * 3 // 4, side
    scale = min(h / image.shape[0], w / image.shape[1])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tile = np.full((h, w, 3), 30, np.uint8)
    y, x = (h - image.shape[0]) // 2, (w - image.shape[1]) // 2
    tile[y:y + image.shape[0], x:x + image.shape[1]] = image[:h, :w]
    return tile
