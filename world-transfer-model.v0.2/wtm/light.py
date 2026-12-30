"""Light in closed form: how to read it off a picture, take it away and put another one on.

The model of a picture is the simplest that separates the two things the document wants apart, what an entity *is*
(albedo) and how it is lit:

    I(q) = A(q) · exp(l + s · q)        in linear RGB, q = (u, v) in [-1, 1]² across the entity

* l, three numbers, belongs to the scene: colour and strength of its light, read off the whole picture with
  shades-of-grey (Finlayson and Trezzi, 2004). A red car does not make the scene's light red.
* s, two numbers, belongs to the entity: which side is brighter. It is the slope of a plane fitted to log luminance, so
  the entity's own colour, a constant in the logarithm, drops out.

An entity without its light, A, is what the TransformEncoder sees. The light, (l, s), is part of the invariant
representation. Dark paint on one side of an entity is read as shade: that is the limit of this model.
"""

from __future__ import annotations

import torch
from torch import Tensor

LUMA = (0.2126, 0.7152, 0.0722)         # Rec. 709, for linear RGB
NORM = 6                                # shades-of-grey: 1 would be the mean colour, infinity the brightest point
WHITE = 0.7                             # albedo of what the scene's light alone would show at full strength
MAX_SLOPE = 1.0                         # of log luminance over half an entity: exp(2) from side to side
RIDGE = 0.02                            # pulls the slope of a small or thin entity to 0
DARK = 1e-3                             # of linear RGB: below it a logarithm says more about noise than about light


def to_linear(srgb: Tensor) -> Tensor:
    """sRGB in 0-1 -> linear RGB."""
    return torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: Tensor) -> Tensor:
    """Linear RGB -> sRGB in 0-1; what is brighter than white becomes white."""
    x = linear.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)


def scene_light(image: Tensor) -> Tensor:
    """l, the (B, 3) logarithm of the light's colour and strength, from (B, 3, H, W) sRGB pictures."""
    level = (to_linear(image) ** NORM).mean((2, 3)) ** (1 / NORM)
    return (level.clamp_min(DARK) / WHITE).log()


def grid(h: int, w: int, like: Tensor) -> Tensor:
    """(2, h, w): u to the right and v down, -1 to 1 from edge to edge, at the centres of the cells."""
    v, u = torch.meshgrid((torch.arange(h) * 2 + 1) / h - 1, (torch.arange(w) * 2 + 1) / w - 1, indexing="ij")
    return torch.stack([u, v]).to(like)


def fit_plane(value: Tensor, weight: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
    """Weighted least squares of value ~ mean + slope · q. value, weight: (B, H, W). q: (B, 2, H, W) or (2, H, W).

    Returns the weighted mean (B,) and the slope (B, 2). Differentiable: the losses read light with it too."""
    if q.dim() == 3:
        q = q.expand(len(value), -1, -1, -1)
    w = weight / weight.sum((1, 2), keepdim=True).clamp_min(1e-6)
    mean = (w * value).sum((1, 2))
    centred = q - (w[:, None] * q).sum((2, 3), keepdim=True)
    moments = torch.einsum("bhw,bihw,bjhw->bij", w, centred, centred)
    cross = torch.einsum("bhw,bihw,bhw->bi", w, centred, value - mean[:, None, None])
    ridge = RIDGE * torch.eye(2, device=value.device, dtype=value.dtype)
    return mean, torch.linalg.solve(moments + ridge, cross)


def log_luma(linear: Tensor) -> Tensor:
    """(B, 3, H, W) linear RGB -> (B, H, W) logarithm of its luminance."""
    return (linear * linear.new_tensor(LUMA).view(3, 1, 1)).sum(1).clamp_min(DARK).log()


def shading(image: Tensor, alpha: Tensor) -> Tensor:
    """s, the (B, 2) slope of an entity's light, from its (B, 3, H, W) sRGB cut-out and (B, 1, H, W) mask."""
    _, slope = fit_plane(log_luma(to_linear(image)), alpha[:, 0], grid(*image.shape[2:], image))
    return slope.clamp(-MAX_SLOPE, MAX_SLOPE)


def log_gain(light: Tensor, q: Tensor) -> Tensor:
    """l + s · q, (B, 3, H, W): the logarithm of the light that falls on each point, for light = (l, s) of shape (B, 5)."""
    if q.dim() == 3:
        q = q.expand(len(light), -1, -1, -1)
    return light[:, :3, None, None] + torch.einsum("bi,bihw->bhw", light[:, 3:], q)[:, None]


def unlit(image: Tensor, light: Tensor) -> Tensor:
    """A cut-out without its light, (B, 3, H, W) sRGB. light: (B, 5), the scene's l and the entity's s."""
    return to_srgb(to_linear(image) / log_gain(light, grid(*image.shape[2:], image)).exp())


def lit(albedo: Tensor, light: Tensor, q: Tensor | None = None) -> Tensor:
    """The inverse of `unlit`. q: where the pixels of `albedo` lie on the entity; default: it fills the picture."""
    return to_srgb(to_linear(albedo) * log_gain(light, grid(*albedo.shape[2:], albedo) if q is None else q).exp())
