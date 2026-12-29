"""Paths between two codes, and the pictures along them.

`lerp` walks the straight line. `slerp` walks the arc: it turns the direction at a constant speed. A Gaussian in many
dimensions has nearly all its mass close to a sphere of radius sqrt(d), and two random directions are nearly at right
angles there. The middle of the straight line is then 1 / sqrt(2) = 71% as far from the origin as its ends, in a place
where the decoder was hardly ever trained, and the arc stays at the distance of its ends (White, 2016).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from .model import BetaVAE

LatentPath = Callable[[Tensor, Tensor, Tensor], Tensor]       # (code, code, alpha) -> the code at alpha


def lerp(z_a: Tensor, z_b: Tensor, alpha: Tensor) -> Tensor:
    """(1 - alpha) z_a + alpha z_b. Codes are (..., d); alpha is (...), with the usual broadcasting."""
    a = alpha[..., None]
    return (1 - a) * z_a + a * z_b


def slerp(z_a: Tensor, z_b: Tensor, alpha: Tensor) -> Tensor:
    """sin((1 - alpha) W) / sin(W) z_a + sin(alpha W) / sin(W) z_b, with W the angle between the codes.

    Codes are (..., d); alpha is (...), with the usual broadcasting. Codes of different lengths give an arc of an
    ellipse, whose length goes smoothly from one to the other. Where sin(W) is 0 the formula is 0 / 0 and the straight
    line takes over: for parallel codes it is the limit, for opposite ones no arc is shorter than the others.
    """
    u, v = (z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12) for z in (z_a, z_b))
    # Not arccos(u . v): near 0 and 180 degrees the cosine hardly changes, and float32 loses half the digits of W
    angle = 2 * torch.atan2((u - v).norm(dim=-1), (u + v).norm(dim=-1))[..., None]
    a, sine = alpha[..., None], angle.sin()
    arc = (((1 - a) * angle).sin() * z_a + (a * angle).sin() * z_b) / sine
    return torch.where(sine.abs() < 1e-6, lerp(z_a, z_b, alpha), arc)


PATHS: dict[str, LatentPath] = {"slerp": slerp, "lerp": lerp}


@torch.inference_mode()
def morph(net: BetaVAE, x_a: Tensor, x_b: Tensor, steps: int, path: LatentPath = slerp) -> Tensor:
    """(steps, 3, S, S) in [-1, 1]: the pictures at evenly spaced places between x_a and x_b, (3, S, S) in [-1, 1].

    The ends of the path are the means of the two codes, without noise, so the same pictures give the same morph. `net`
    must be in eval mode: batch norm would otherwise mix the frames.
    """
    mu, _ = net.encode(torch.stack([x_a, x_b]))
    return net.decode(path(mu[:1], mu[1:], torch.linspace(0, 1, steps)))
