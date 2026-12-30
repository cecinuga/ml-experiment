"""What the network is asked for: L = L_rec + lambda_l · L_lighting + lambda_p · L_pose, the document's loss.

No term reads a name or a pair of scenes. L_rec compares a rebuilt entity with itself. The other two judge an entity
that was put in another one's place, where there is nothing to compare with: they measure its light and its pose in
closed form, and ask for those of the input.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .light import DARK, fit_plane, log_luma, to_linear
from .pretrained import STRIDE, Autoencoder


def pixel_gap(latent: Tensor, target: Tensor, own: Tensor, autoencoder: Autoencoder) -> Tensor:
    """(B,): the mean absolute error of the colours of rebuilt entities, seen through the frozen decoder.

    Why not compare latents? Because they lie. An entity that is encoded a little less sharp has a latent error of 0.44
    and looks right; a blurred latent has one of 0.30 and looks wrong (README, "What went wrong first").

    Decoding is the dear part, so it gets a small piece of each entity: latent and target (B, 16, p, p). own:
    (B, 1, n·p, n·p), where the entity is seen in the photo. Only that counts."""
    ours = autoencoder.decode(latent)
    with torch.no_grad():
        theirs = autoencoder.decode(target)
    weight = F.interpolate(own, ours.shape[2:], mode="nearest")
    return ((ours - theirs).abs().mean(1, keepdim=True) * weight).sum((1, 2, 3)) / weight.sum((1, 2, 3)).clamp_min(1)


def light_gap(latent: Tensor, wanted: Tensor, alpha: Tensor, q: Tensor, autoencoder: Autoencoder) -> Tensor:
    """(B,): how far the light on entities, seen through the frozen decoder, is from the light it should be.

    latent (B, 16, p, p). wanted: (B, 3, p, p) linear RGB of its cells in the right light. alpha, q: how much of each cell
    is the entity, and where the cell lies on it. A linear map from latents to colours would save the decoding, and was here
    first: the network learned to please the map and not the eye (README, "What went wrong first")."""
    seen = F.avg_pool2d(to_linear(autoencoder.decode(latent).clamp(0, 1.2)), STRIDE)
    gap = (light_of(seen, alpha, q) - light_of(wanted, alpha, q)).abs()
    return gap[:, :3].mean(1) + gap[:, 3:].mean(1)


def pieces(maps: Tensor, corner: Tensor, patch: int) -> Tensor:
    """The (B, C, patch, patch) piece of each of (B, C, h, w) maps that starts at corner (B, 2) = (x, y)."""
    i, b = torch.arange(patch, device=maps.device), torch.arange(len(maps), device=maps.device)
    rows, columns = corner[:, 1, None, None] + i[None, :, None], corner[:, 0, None, None] + i[None, None, :]
    return maps[b[:, None, None], :, rows, columns].movedim(-1, 1)


def corners(cover: Tensor, patch: int, generator: torch.Generator) -> Tensor:
    """For each of (B, 1, h, w) covers the corner of a piece around a random cell of it, (B, 2) = (x, y)."""
    h, w = cover.shape[2:]
    cell = torch.multinomial(cover.flatten(1).float().cpu() + 1e-6, 1, generator=generator)[:, 0]
    middle = torch.stack([cell % w, cell // w], 1) - patch // 2
    return torch.minimum(middle.clamp_min(0), torch.tensor([w - patch, h - patch])).to(cover.device)


def outline_gap(shape: Tensor, own: Tensor, other: Tensor) -> Tensor:
    """(B,): the area where the transparency (B, 1, h, w) is wrong, as a share of the entity's.

    What lies behind another object is unknown, so nothing is asked there."""
    return ((shape - own).abs() * (1 - other)).sum((1, 2, 3)) / own.sum((1, 2, 3)).clamp_min(1)


def light_of(linear: Tensor, weight: Tensor, q: Tensor) -> Tensor:
    """(B, 5): the mean logarithm of (B, 3, h, w) colours over an entity, and the slope of its log luminance."""
    mass = weight.sum((2, 3)).clamp_min(1e-6)
    level = (linear.clamp_min(DARK).log() * weight).sum((2, 3)) / mass
    return torch.cat([level, fit_plane(log_luma(linear), weight[:, 0], q)[1]], 1)
