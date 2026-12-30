"""Where things go: position and size, guaranteed by geometry, and the picture put together again.

A reference entity is laid onto the latent grid of the scene by one affine map. Position, size, mirroring and the turn
in the picture's plane are all in that map, so no network can get them wrong. Each entity is drawn in a window just
large enough for it, and the windows are then stacked: regions first, objects from far to near.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

WINDOW = 8                              # cells: windows are 8, 16, 24, ... cells wide, up to the whole scene
SOLID = 0.3                             # a cell of a mask above this belongs to the outline


@dataclass
class Placement:
    """How the canvases of B references are laid onto the scene."""
    frame: Tensor                       # (B, 4) centre x, y and half width, height of the canvas, shares of the scene
    mirror: Tensor                      # (B,) bool, done first
    turn: Tensor                        # (B,) radians, done second, clockwise on the screen

    def __getitem__(self, i: Tensor) -> "Placement":
        return Placement(self.frame[i], self.mirror[i], self.turn[i])


def outline(alpha: Tensor) -> tuple[Tensor, Tensor]:
    """The box around (B, 1, K, K) masks on their own canvas, -1 to 1: its centre (B, 2) and half sides (B, 2)."""
    k, out = alpha.shape[-1], []
    for axis in (2, 3):                                             # collapse rows for x, columns for y
        there = (alpha[:, 0].amax(axis - 1) > SOLID * alpha.amax((1, 2, 3))[:, None]).to(torch.uint8)
        first, last = there.argmax(1), k - 1 - there.flip(1).argmax(1)
        out.append(((first + last + 1) / k - 1, (last + 1 - first) / k))
    return torch.stack([c for c, _ in out], 1), torch.stack([h for _, h in out], 1)


def to_reference(q: Tensor, p: Placement) -> Tensor:
    """Points (B, 2, h, w) of the laid canvas -> the points of the reference's own canvas that go there."""
    c, s = p.turn.cos()[:, None, None], p.turn.sin()[:, None, None]
    x, y = c * q[:, 0] + s * q[:, 1], c * q[:, 1] - s * q[:, 0]
    return torch.stack([torch.where(p.mirror[:, None, None], -x, x), y], 1)


def turned(maps: Tensor, mirror: Tensor, turn: Tensor) -> Tensor:
    """(B, C, K, K) maps mirrored and turned on their own canvas; what comes in from outside is 0."""
    k = maps.shape[-1]
    centred = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=maps.device).expand(len(maps), -1)
    p = Placement(centred, mirror, turn)
    at = to_reference(cells(torch.zeros(len(maps), 2, device=maps.device), k, k) * 2 - 1, p)
    return F.grid_sample(maps, at.movedim(1, -1), padding_mode="zeros", align_corners=False)


def fit_frame(alpha: Tensor, mirror: Tensor, turn: Tensor, box: Tensor, frame: Tensor, region: Tensor) -> Placement:
    """Lay references with masks `alpha` where the input entities are.

    An object gets the *area* of the input's box, keeps its own proportions, and stands on the same spot (the middle of
    the lower side). A region gets the input's frame: it fills the place it is given."""
    middle, half = outline(turned(alpha, mirror, turn))
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    zoom = (w * h / (4 * half.prod(1)).clamp_min(1e-6)).sqrt()
    x = (box[:, 0] + box[:, 2]) / 2 - zoom * middle[:, 0]
    y = box[:, 3] - zoom * (middle[:, 1] + half[:, 1])
    laid = torch.where(region[:, None], frame, torch.stack([x, y, zoom, zoom], 1))
    return Placement(laid, mirror & ~region, torch.where(region, 0.0, turn))


def cells(origin: Tensor, size: int, grid: int) -> Tensor:
    """(B, 2, size, size): the centres of the cells of windows, as shares of the scene. origin: (B, 2) x, y in cells."""
    i = torch.arange(size, device=origin.device) + 0.5
    x = (origin[:, 0, None, None] + i[None, None, :]).expand(-1, size, -1)
    y = (origin[:, 1, None, None] + i[None, :, None]).expand(-1, -1, size)
    return torch.stack([x, y], 1).float() / grid


def windows(p: Placement, grid: int, cover: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """For each placement the smallest window that holds it with a cell to spare: its size (B,) and origin (B, 2).

    cover: (B, 4) left, top, right, bottom of what each window has to hold besides."""
    reach = p.frame[:, 2:] * (1 + 0.4 * torch.sin(2 * p.turn).abs())[:, None]     # the corners of a turned canvas
    low, high = (p.frame[:, :2] - reach).clamp(0, 1), (p.frame[:, :2] + reach).clamp(0, 1)
    if cover is not None:
        low, high = torch.minimum(low, cover[:, :2]), torch.maximum(high, cover[:, 2:])
    low, high = low * grid - 1, high * grid + 1
    need = (high.ceil().clamp(max=grid) - low.floor().clamp(min=0)).amax(1)
    size = (torch.ceil(need / WINDOW) * WINDOW).clamp(WINDOW, grid).long()
    origin = ((low + high) / 2 - size[:, None] / 2).round().long()
    return size, torch.minimum(origin.clamp_min(0), grid - size[:, None])


def lay(maps: Tensor, p: Placement, origin: Tensor, size: int, grid: int) -> tuple[Tensor, Tensor]:
    """Resample (B, C, K, K) maps, the last channel a mask, into windows: (B, C, size, size), and q, where each cell
    lies on the laid canvas (-1 to 1 from edge to edge).

    Maps that shrink are averaged first, by 2, 4 or 8, so that every cell of them counts."""
    q = (cells(origin, size, grid) - p.frame[:, :2, None, None]) / p.frame[:, 2:, None, None]
    at = to_reference(q, p).movedim(1, -1)
    level = (maps.shape[-1] / (2 * p.frame[:, 2:].amax(1) * grid)).log2().round().clamp(0, 3).long()
    out = maps.new_zeros(*maps.shape[:2], size, size)
    for n in level.unique().tolist():
        i = level == n
        small = F.avg_pool2d(maps[i], 2 ** n) if n else maps[i]
        colours = F.grid_sample(small[:, :-1], at[i], padding_mode="reflection", align_corners=False)
        mask = F.grid_sample(small[:, -1:], at[i], padding_mode="zeros", align_corners=False)
        out[i] = torch.cat([colours, mask], 1).to(out)
    return out, q


def cut_windows(maps: Tensor, scene: Tensor, origin: Tensor, size: int) -> Tensor:
    """The windows (B, C, size, size) of (S, C, g, g) maps, the b-th from the map `scene[b]`."""
    i = torch.arange(size, device=origin.device)
    rows, columns = origin[:, 1, None, None] + i[None, :, None], origin[:, 0, None, None] + i[None, None, :]
    return maps[scene[:, None, None], :, rows, columns].movedim(-1, 1)


def fill_holes(rgba: Tensor) -> Tensor:
    """Spread the colours of (B, 4, K, K) cut-outs over what their masks leave out: smoothly, and from close by if possible.

    A pyramid of ever coarser means of what is visible, read from the coarsest to the finest: each level replaces the
    one before it as far as it knows better (pull-push, Gortler et al., 1996)."""
    alpha = rgba[:, 3:]
    levels = [(rgba[:, :3] * alpha, alpha)]
    while levels[-1][1].shape[-1] > 1:
        levels.append(tuple(F.avg_pool2d(x, 2, ceil_mode=True) for x in levels[-1]))
    total, weight = levels[-1]
    out = total / weight.clamp_min(1e-6)
    for total, weight in reversed(levels[:-1]):
        out = F.interpolate(out, weight.shape[2:], mode="bilinear", align_corners=False)
        known = weight if weight is alpha else (4 * weight).clamp(max=1)            # a quarter full is enough for a mean
        out = torch.lerp(out, total / weight.clamp_min(1e-6), known)
    return out


def ground_plan(labels: np.ndarray, regions: list[int], stride: int) -> np.ndarray:
    """(R, g, g) float32: how much of each cell belongs to each region of `labels` (S, S), objects taken away.

    What an object hid goes to the nearest region. The regions then cover the whole scene, once."""
    if not regions:
        raise ValueError("This scene has no region (road, sky, grass ...) to stand on.")
    known = np.isin(labels, regions)
    _, nearest = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of_label = np.zeros(nearest.max() + 1, labels.dtype)
    of_label[nearest[known]] = labels[known]
    full, g = of_label[nearest], labels.shape[0] // stride
    return np.stack([(full == r).reshape(g, stride, g, stride).mean((1, 3), dtype=np.float32) for r in regions])


def extent(plan: np.ndarray) -> np.ndarray:
    """(R, 4) float32: left, top, right, bottom of (R, S, S) maps, shares of the scene. (1, 1, 0, 0) for an empty map."""
    out = np.tile(np.float32([1, 1, 0, 0]), (len(plan), 1))
    for box, one in zip(out, plan):
        for axis in (0, 1):
            there = np.flatnonzero(one.any(axis))
            if len(there):
                box[axis], box[axis + 2] = there[0] / plan.shape[-1], (there[-1] + 1) / plan.shape[-1]
    return out


def far_to_near(box: Tensor) -> Tensor:
    """The order in which objects are stacked: what stands higher in the picture is farther away."""
    return box[:, 3].argsort()
