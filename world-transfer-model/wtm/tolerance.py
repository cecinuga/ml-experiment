"""Tolerances: how far each invariant may move, chosen at inference and kept exactly.

The world pulls an invariant v (position, size, light) from the input's value v_in toward its own habit v_world, and
the user allows a distance tol. The closest value to the world inside the allowed ball,

    min |v - v_world|^2   subject to   |v - v_in| <= tol,

is the projection of v_world on the ball. It has a closed form, so it needs no weight and no training, and it is a
hard bound. (A penalty lambda |v - v_in|^2 instead gives a violation |v_world - v_in| / (1 + lambda): proportional to
the pull, hence different for every object, and never a threshold.)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Tolerances:
    """How far the output may be from the input. 0 keeps the input's value, infinity takes the world's."""
    position: float = 0.0                   # shift, in object sizes
    size: float = 0.0                       # change of the log size: 0.1 is about 10%
    light: float = 0.0                      # change of (log gain R, G, B, direction)
    purpose: float = 2.0                    # cosine distance to the nearest analogue; farther = keep the object


def project(v_in: Tensor, v_world: Tensor, tol: float | Tensor) -> Tensor:
    """The point nearest to v_world within distance tol of v_in. The last dimension is the vector."""
    step = v_world - v_in
    length = step.norm(dim=-1, keepdim=True)
    return v_in + step * (tol / length.clamp_min(1e-12)).clamp(max=1.0) if not _infinite(tol) else v_world


def _infinite(tol: float | Tensor) -> bool:
    return not isinstance(tol, Tensor) and tol == float("inf")


def violation(v_in: Tensor, v_out: Tensor) -> Tensor:
    """How far an invariant moved, without the last dimension."""
    return torch.linalg.vector_norm(v_out - v_in, dim=-1)
