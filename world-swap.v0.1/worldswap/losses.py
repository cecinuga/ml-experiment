"""What the segmenter learns from: which cells answer for which object, and how wrong they are.

The maths is that of YOLOv8-seg: task-aligned assignment (Feng et al. 2021), complete IoU and distribution
focal loss for boxes, binary cross-entropy for classes and masks. Three things are done differently, for
memory and because of the labels; each one gives the same loss, or the same loss on average:

- **Assignment on pairs.** Only (object, cell inside its box) pairs are scored, not every object against
  every cell of a padded batch.
- **Masks at sampled points.** The reference compares whole prototype maps, for every one of the ~10 cells
  that answer for an object, inside the object's box. Here every object draws `points` cells of its box,
  shared by its answers. The mean over random points is an unbiased estimate of the mean over the box
  (the idea of PointRend, Kirillov et al. 2020), at a cost that does not grow with the image.
- **Classes nobody looked for do not count.** LVIS checked each photo for some classes only. Where a class
  was not checked, predicting it costs nothing: "unlabelled" is not "absent" (federated loss, Gupta 2019).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .data import Batch
from .model import BINS, PROTO_STRIDE, STRIDES, Raw, Segmenter

# A thin object (a pole!) may contain no cell centre at all, and nothing would then answer for it: when looking
# for cells, a side is taken as at least this many pixels.
THINNEST = STRIDES[1]
# An answer teaches in proportion to its overlap with the object. At zero overlap it would teach nothing, its
# box would stay bad, and the object would be given up while the loss looks fine: learning one batch of 99
# objects by heart, 16 kept an answer when metrics below 1e-9 were dropped, 90 when only zeros were, and 94
# with this floor (AP50 0.14, 0.85 and 0.88).
LEAST_OVERLAP = 0.01


@dataclass
class LossWeights:
    """Published gains of YOLOv8-seg. points: mask cells sampled per object; 0 = every cell of its box."""

    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5
    mask: float = 7.5
    points: int = 128


@dataclass
class Assignment:
    """For each of the N objects, up to K cells that answer for it."""

    cell: Tensor        # (N, K) int64
    valid: Tensor       # (N, K) bool
    quality: Tensor     # (N, K) float, 0-1: the class score this answer should reach


def complete_iou(a: Tensor, b: Tensor) -> Tensor:
    """CIoU (Zheng et al. 2020) of boxes (..., 4) x0, y0, x1, y1: IoU minus a penalty for distance and shape."""
    eps = 1e-7
    wa, ha = a[..., 2] - a[..., 0], a[..., 3] - a[..., 1] + eps
    wb, hb = b[..., 2] - b[..., 0], b[..., 3] - b[..., 1] + eps
    lo, hi = torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])
    inter = (hi - lo).clamp(min=0).prod(-1)
    iou = inter / (wa * ha + wb * hb - inter + eps)
    outer = torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])
    distance = (a[..., :2] + a[..., 2:] - b[..., :2] - b[..., 2:]).square().sum(-1) / 4
    shape = 4 / math.pi ** 2 * (torch.atan(wb / hb) - torch.atan(wa / ha)).square()
    with torch.no_grad():
        trade = shape / (shape - iou + 1 + eps)
    return iou - distance / (outer.square().sum(-1) + eps) - trade * shape


@torch.no_grad()
def assign(scores: Tensor, boxes: Tensor, centres: Tensor, batch: Batch, k: int = 10) -> Assignment:
    """Pick the cells that already do best at class AND box: metric = sqrt(score) * IoU^6, the k best per object.

    scores: (B, A, C) logits. boxes: (B, A, 4) pixels. centres: (A, 2) pixels. A cell wanted by two objects goes
    to the one it overlaps most.
    """
    n_cells, n = len(centres), len(batch.boxes)
    k = min(k, n_cells)
    middle, size = (batch.boxes[:, :2] + batch.boxes[:, 2:]) / 2, batch.boxes[:, 2:] - batch.boxes[:, :2]
    reach = size.clamp(min=THINNEST) / 2
    obj, cell = ((centres[None] - middle[:, None]).abs() < reach[:, None]).all(-1).nonzero(as_tuple=True)
    photo = batch.photo[obj]
    iou = complete_iou(batch.boxes[obj], boxes[photo, cell]).clamp(min=LEAST_OVERLAP)
    metric = scores[photo, cell, batch.labels[obj]].sigmoid().sqrt() * iou.pow(6)

    table = torch.zeros(n, n_cells, device=boxes.device)
    table[obj, cell] = metric
    best, cells_ = table.topk(k, 1)
    valid = best > 0
    overlap = table.zero_().index_put_((obj, cell), iou).gather(1, cells_) * valid

    key = batch.photo[:, None] * n_cells + cells_
    claim = overlap + 1e-6 * torch.arange(n, device=boxes.device)[:, None]      # ties go to the smaller object
    winner = torch.zeros(len(scores) * n_cells, device=boxes.device)
    winner.scatter_reduce_(0, key[valid], claim[valid], "amax")
    valid &= claim == winner[key]
    best, overlap = best * valid, overlap * valid
    quality = best / best.amax(1, keepdim=True).clamp(min=1e-30) * overlap.amax(1, keepdim=True)
    return Assignment(cells_, valid, quality)


def class_weights(batch: Batch, centres: Tensor, classes: int) -> Tensor:
    """(B, A, C) bool: may this cell be told "there is no such thing here"? Not where the class was not
    checked, nor inside a region marked as "some, uncounted" (crowds, slivers)."""
    right = centres[None, :, 0] >= batch.split[:, :1]
    low = centres[None, :, 1] >= batch.split[:, 1:]
    quadrant = right.long() + 2 * low.long()                                                # (B, A)
    weights = batch.checked.gather(1, quadrant[..., None].expand(-1, -1, classes))
    for photo, cls, *box in batch.ignore.tolist():
        x0, y0, x1, y1 = box
        inside = (centres[:, 0] >= x0) & (centres[:, 0] <= x1) & (centres[:, 1] >= y0) & (centres[:, 1] <= y1)
        weights[int(photo), inside, int(cls)] = False
    return weights


def side_distribution_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Distribution focal loss: a distance of 3.3 cells = 0.7 of bin 3 and 0.3 of bin 4.
    logits: (P, 4 * BINS), target: (P, 4) in cells. Returns (P,)."""
    target = target.clamp(0, BINS - 1 - 0.01)
    left = target.long()
    share = target - left
    logp = logits.unflatten(-1, (4, BINS)).log_softmax(-1)
    pick = lambda b: logp.gather(-1, b[..., None])[..., 0]
    return -(pick(left) * (1 - share) + pick(left + 1) * share).mean(-1)


def _spread_points(n: int, count: int, device) -> Tensor:
    """(n, count, 2) points in 0-1: one low-discrepancy sequence per object, randomly shifted, so that few
    points cover a box evenly and every position stays equally likely (Cranley-Patterson rotation)."""
    g = 1.32471795724474602596                                                              # the plastic number
    steps = torch.arange(1, count + 1, device=device)[:, None] * torch.tensor([1 / g, 1 / g ** 2], device=device)
    return (torch.rand(n, 1, 2, device=device) + steps[None]) % 1


def mask_loss(coefs: Tensor, protos: Tensor, batch: Batch, points: int) -> Tensor:
    """(N, K) binary cross-entropy of each answer's mask, averaged inside the object's box.

    coefs: (N, K, 32). protos: (B, 32, h, w).
    """
    h, w = protos.shape[-2:]
    boxes = batch.boxes / PROTO_STRIDE
    if points:
        at = boxes[:, None, :2] + _spread_points(len(boxes), points, boxes.device) * (boxes[:, None, 2:] - boxes[:, None, :2])
        x, y = at[..., 0].long().clamp(0, w - 1), at[..., 1].long().clamp(0, h - 1)
        photo = batch.photo[:, None].expand_as(x)
        values = protos.permute(0, 2, 3, 1)[photo, y, x].float()                            # (N, P, 32)
        target = (batch.maps[photo, y, x] == batch.slot[:, None]).float()[:, None]
        logits = coefs @ values.transpose(1, 2)                                             # (N, K, P)
        return F.binary_cross_entropy_with_logits(logits, target.expand_as(logits), reduction="none").mean(-1)
    # the reference: every cell of the photo, weighted by how much of it lies in the box
    out, ys, xs = coefs.new_zeros(coefs.shape[:2]), torch.arange(h, device=boxes.device), torch.arange(w, device=boxes.device)
    for b in batch.photo.unique().tolist():
        mine = (batch.photo == b).nonzero()[:, 0]
        x0, y0, x1, y1 = boxes[mine].T[:, :, None]
        cover_y = (torch.minimum(ys + 1, y1) - torch.maximum(ys, y0)).clamp(min=0)
        cover_x = (torch.minimum(xs + 1, x1) - torch.maximum(xs, x0)).clamp(min=0)
        cover = (cover_y[:, :, None] * cover_x[:, None]).flatten(1)[:, None]                # (n, 1, h * w)
        target = (batch.maps[b].flatten() == batch.slot[mine, None]).float()[:, None]
        logits = coefs[mine] @ protos[b].float().flatten(1)                                 # (n, K, h * w)
        loss = F.binary_cross_entropy_with_logits(logits, target.expand_as(logits), reduction="none") * cover
        out[mine] = loss.sum(-1) / cover.sum(-1)
    return out


def segmentation_loss(model: Segmenter, raw: Raw, batch: Batch, w: LossWeights) -> tuple[Tensor, dict[str, Tensor]]:
    """Weighted sum of the four losses, and each one (detached, already weighted) for the logs."""
    scores, centres = raw.scores.float(), raw.centres * raw.strides[:, None]
    boxes = model.decode_boxes(raw)                                                         # in cells
    pixels = boxes.detach() * raw.strides[:, None]
    may_deny = class_weights(batch, centres, scores.shape[-1])
    # cross-entropy with logits is softplus(x) - x * target, and the target is 0 almost everywhere: summing
    # the first part over all cells and the second over the answers needs no dense target
    cls_loss = (F.softplus(scores) * may_deny).sum()
    zero = scores.new_zeros(())
    parts = dict(box=zero, dfl=zero, mask=zero)
    total_quality = scores.new_ones(())
    if len(batch.boxes):
        a = assign(scores.detach(), pixels, centres, batch)
        n, k = a.valid.nonzero(as_tuple=True)
        cell, photo, quality = a.cell[n, k], batch.photo[n], a.quality[n, k]
        total_quality = quality.sum().clamp(min=1)
        x = scores[photo, cell, batch.labels[n]]
        denied = may_deny[photo, cell, batch.labels[n]]
        cls_loss = cls_loss + (F.softplus(x) * ~denied - x * quality).sum()
        if len(n):
            target = batch.boxes[n] / raw.strides[cell, None]
            parts["box"] = ((1 - complete_iou(boxes[photo, cell], target)) * quality).sum() / total_quality
            sides = torch.cat([raw.centres[cell] - target[:, :2], target[:, 2:] - raw.centres[cell]], -1)
            parts["dfl"] = (side_distribution_loss(raw.boxes[photo, cell].float(), sides) * quality).sum() / total_quality
            coefs = raw.coefs[batch.photo[:, None], a.cell].float()                         # (N, K, 32)
            parts["mask"] = (mask_loss(coefs, raw.protos, batch, w.points) * a.valid).sum() / len(n)
    parts["cls"] = cls_loss / total_quality
    parts = {name: value * getattr(w, name) for name, value in parts.items()}
    return sum(parts.values()), {name: value.detach() for name, value in parts.items()}
