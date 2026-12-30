"""Pose in closed form: how an entity stands, read off its silhouette.

A pose must mean the same for a car and for the carriage that replaces it, so it can't be the outline itself. Two
numbers of the outline survive a change of shape:

* tilt. The long axis of a car is horizontal and that of a tree is vertical, and neither is tilted. So the tilt is the
  angle of the long axis *modulo 90 degrees*: 0 for both, 10 for a car on a ramp and for a leaning tree. As a vector it
  is e · (cos 4θ, sin 4θ): the 4 folds 90 degrees onto a full turn, and e, how elongated the outline is, lets the vector
  shrink to nothing for a ball, which has no axis.
* facing. To which side the outline is heavier: the skewness of its columns. Mirroring the entity flips its sign.

Both are smooth functions of the mask, so a loss can read them, and turning or mirroring an outline changes them in a
known way, so a reference can be brought into the input's pose without a network (`alignment`). A turn out of the
picture's plane leaves no trace in either: that part of the pose this toy does not see.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .light import grid

FACES = 0.15                            # least |skewness| for a side to be the heavier one
ELONGATED = 0.3                         # least e for an axis to be an axis
MAX_TURN = math.radians(12)             # gravity: what stands or walks leans a little, it does not lie on its side


def pose_of(alpha: Tensor, q: Tensor | None = None) -> Tensor:
    """(B, 3): e·cos 4θ, e·sin 4θ and the skewness of (B, 1, H, W) masks.

    q: (B, 2, H, W), where the pixels lie, if not on a square canvas of its own. e is 0 for a disc, 1 for a line."""
    a = alpha[:, 0]
    q = grid(*a.shape[1:], a).expand(len(a), -1, -1, -1) if q is None else q
    w = a / a.sum((1, 2), keepdim=True).clamp_min(1e-6)
    d = q - (w[:, None] * q).sum((2, 3), keepdim=True)
    xx, yy, xy = ((w * m).sum((1, 2)) for m in (d[:, 0] ** 2, d[:, 1] ** 2, d[:, 0] * d[:, 1]))
    spread = (xx + yy).clamp_min(1e-6)
    c2, s2 = (xx - yy) / spread, 2 * xy / spread                    # e·cos 2θ, e·sin 2θ
    e = (c2 ** 2 + s2 ** 2 + 1e-8).sqrt()
    skew = (w * d[:, 0] ** 3).sum((1, 2)) / xx.clamp_min(1e-6) ** 1.5
    return torch.stack([(c2 ** 2 - s2 ** 2) / e, 2 * c2 * s2 / e, skew], 1)


def tilt(pose: Tensor) -> Tensor:
    """The tilt in radians, -π/4 to π/4, clockwise on the screen (v points down)."""
    return torch.atan2(pose[:, 1], pose[:, 0]) / 4


def elongation(pose: Tensor) -> Tensor:
    return pose[:, :2].norm(dim=1)


def alignment(reference: Tensor, wanted: Tensor) -> tuple[Tensor, Tensor]:
    """The mirroring (bool) and then the turn (radians) that bring outlines of pose `reference` to pose `wanted`.

    Only where both have a heavier side is one mirrored, only where both have an axis is one turned, and never far."""
    a, b = reference[:, 2], wanted[:, 2]
    mirror = (a * b < 0) & (a.abs() > FACES) & (b.abs() > FACES)
    axes = (elongation(reference) > ELONGATED) & (elongation(wanted) > ELONGATED)
    now = torch.where(mirror, -tilt(reference), tilt(reference))
    turn = torch.remainder(tilt(wanted) - now + math.pi / 4, math.pi / 2) - math.pi / 4
    return mirror, torch.where(axes, turn.clamp(-MAX_TURN, MAX_TURN), torch.zeros_like(turn))


def pose_error(pose: Tensor, wanted: Tensor) -> Tensor:
    """(B,), 0 when the poses agree: how far the axes are apart, and whether the heavier side is the wrong one.

    Each part counts as much as both outlines have of it: nothing is asked of a ball. A skewness counts up to 1, or a thin
    pole with a speck beside it would outweigh a whole batch."""
    e = elongation(pose) * elongation(wanted)
    axes = e - (pose[:, :2] * wanted[:, :2]).sum(1)                 # e · e' · (1 - cos 4(θ - θ'))
    side = (-pose[:, 2].clamp(-1, 1) * wanted[:, 2].clamp(-1, 1)).clamp_min(0)
    return axes + side
