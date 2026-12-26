"""Transfer without learned weights: recolour the ground and the sky, erase the objects, paste the best cut-outs.

It has two jobs. It is the baseline a network has to beat (world-swap.v0.1 works this way). And it writes the training
inputs of proposal B: a real scene of world b, crudely sent to world a, is a synthetic input whose correct answer is the
real scene. Its mistakes (old shadows, damaged cut-outs, missing new shadows) are then on the input side only, where a
network learns to undo them, never on the target side, where it would learn to make them.

`keep_detail` is the last step after either network, and has no weights either.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .bank import Bank, Observation, Plan, pick
from .worlds import OBJECTS, SIZE, shading


DETAIL = 15         # pixels: the widest that did not make the bare ground worse on the validation worlds


def place(layers: Tensor, bottom: Tensor, sides: Tensor, oversample: int = 2) -> Tensor:
    """Put pictures into boxes. layers: (N, C, h, w), bottom and sides: (N, 2) pixels. Returns (N, C, SIZE, SIZE),
    zero outside the box. Colours must be multiplied by their coverage, or the borders would bleed."""
    n = SIZE * oversample
    px = (torch.arange(n) + 0.5) / oversample
    x = (px - bottom[:, 0:1]) / (sides[:, 0:1] / 2)
    y = (px - bottom[:, 1:2]) / (sides[:, 1:2] / 2) + 1
    grid = torch.stack([x[:, None].expand(-1, n, -1), y[:, :, None].expand(-1, -1, n)], -1)
    return F.avg_pool2d(F.grid_sample(layers, grid, align_corners=False), oversample)


def ground_mask(horizon: Tensor) -> Tensor:
    """1 below the horizon, (B, 1, SIZE, SIZE), with one soft row."""
    return ((torch.arange(SIZE) + 0.5)[None] - horizon[:, None] + 0.5).clamp(0, 1)[:, None, :, None].expand(
        -1, -1, -1, SIZE)


def spread_stuff(stuff: Tensor, horizon: Tensor) -> Tensor:
    """Stretch the ground and sky cut-outs (B, 2, 3, h, w) over their regions: (B, 3, SIZE, SIZE)."""
    b = len(stuff)
    half, full = torch.full((b,), SIZE / 2), torch.full((b,), float(SIZE))
    # one pixel of margin on each side, so that the soft row of the horizon is covered
    ground = place(F.pad(stuff[:, 0], (1, 1, 1, 1), "replicate"), torch.stack([half, full + 2], -1),
                   torch.stack([full + 8, SIZE - horizon + 4], -1), 1)
    sky = place(F.pad(stuff[:, 1], (1, 1, 1, 1), "replicate"), torch.stack([half, horizon + 2], -1),
                torch.stack([full + 8, horizon + 4], -1), 1)
    below = ground_mask(horizon)
    return ground * below + sky * (1 - below)


def compose(background: Tensor, layers: Tensor) -> tuple[Tensor, Tensor]:
    """Paint layers over a background, far to near. layers: (B, N, C + 1, H, W), colour times coverage, then coverage.
    Returns the picture (B, C, H, W) and the coverage of all layers together (B, 1, H, W)."""
    picture, cover = background, torch.zeros_like(background[:, :1])
    for i in range(layers.shape[1]):
        a = layers[:, i, -1:]
        picture = picture * (1 - a) + layers[:, i, :-1]
        cover = cover * (1 - a) + a
    return picture, cover


def paste(image: Tensor, seen: Observation, plan: Plan, bank: Bank, erase: Tensor | None = None,
          shade: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Transfer images (B, 3, SIZE, SIZE) into the plan's world with its best cut-outs. No learned weight.
    Returns the pictures and what is visible of each object, (B, OBJECTS, SIZE, SIZE).

    Both maps are (B, 1, SIZE, SIZE) and serve the training inputs only: `erase` (bool) is filled with plain ground, as
    the place of an erased object is, and the background is multiplied by `shade`."""
    b = len(image)
    covered = F.max_pool2d(seen.visible.amax(1, keepdim=True), 3, 1, 1) > 0.05
    if erase is not None:
        covered = covered | erase
    below = ground_mask(seen.horizon) > 0.5
    fresh = spread_stuff(bank.stuff[plan.world, :, :3], seen.horizon) * plan.light[:, :3, None, None].exp()
    background = torch.zeros_like(image)
    for region in (below, ~below):                                          # keep the picture's own detail
        free = (region & ~covered).float()
        mean = (image * free).sum((2, 3), keepdim=True) / free.sum((2, 3), keepdim=True).clamp_min(1)
        detail = torch.where(covered, 1.0, image / mean.clamp_min(0.02))
        background = background + region * fresh * detail
    if shade is not None:
        background = background * shade
    crop = pick(bank.crop, plan.world, plan.index[..., 0]).flatten(0, 1)
    layers = place(torch.cat([crop[:, :3] * crop[:, 3:], crop[:, 3:]], 1), plan.bottom.flatten(0, 1),
                   plan.sides.flatten(0, 1)).unflatten(0, (b, OBJECTS))
    layers = lit(layers, plan) * replaced(seen, plan)
    picture = restore_kept(compose(background, layers)[0].clamp(0, 1), image, seen, plan)
    return picture, visible_parts(layers[:, :, 3])


def shadow_zone(seen: Observation, width: Tensor) -> Tensor:
    """The ground around the feet of objects `width` (B, OBJECTS) pixels wide, where their shadows can be: a generous
    box, for no rule of the renderer is used here. (B, 1, SIZE, SIZE) bool."""
    px = torch.arange(SIZE) + 0.5
    near_x = (px - seen.anchor[..., 0, None]).abs() < 1.2 * width[..., None] + 1
    near_y = (px - seen.anchor[..., 1, None]).abs() < 0.2 * width[..., None] + 2
    box = near_x[..., None, :] & near_y[..., :, None] & seen.present[..., None, None]
    return box.any(1, keepdim=True) & (ground_mask(seen.horizon) > 0.5)


def rough_shadows(seen: Observation, plan: Plan, g: torch.Generator) -> Tensor:
    """What is left of the ground's brightness, (B, 1, SIZE, SIZE), under made-up shadows of the plan's objects: soft
    ellipses on the side away from the light, with random reach, shape, darkness and softness."""
    def draw(low: float, high: float) -> Tensor:
        return low + (high - low) * torch.rand(seen.present.shape, generator=g)

    width = plan.sides[..., 0]
    middle = seen.anchor[..., 0] - draw(0.2, 0.8) * plan.light[:, 3:] * width
    px = torch.arange(SIZE) + 0.5
    u = (px - middle[..., None]) / (draw(0.4, 0.8) * width)[..., None]
    v = (px - seen.anchor[..., 1, None]) / (draw(0.08, 0.22) * width + 1)[..., None]
    r = (u[..., None, :] ** 2 + v[..., :, None] ** 2).sqrt()
    dark = ((1 - r) / draw(0.1, 0.6)[..., None, None] + 0.5).clamp(0, 1) * draw(0.25, 0.6)[..., None, None]
    dark = (dark * seen.present[..., None, None]).amax(1, keepdim=True)
    return 1 - dark * ground_mask(seen.horizon)


def keep_detail(picture: Tensor, cover: Tensor, image: Tensor, seen: Observation, plan: Plan,
                scale: int = DETAIL) -> Tensor:
    """Where nothing had to change, put the input's fine detail back into a network's picture. No learned weight.

    Something had to change where an object is or was, and around the feet of either, where shadows go. Everywhere else
    the picture is multiplied by the input over its own local mean, `scale` pixels wide: the network decides the colour
    of the new ground, the input what lies on it. So what no segmenter reported survives by construction."""
    old = (seen.visible.amax(-2) > 0.05).sum(-1)                            # width in pixels
    changed = shadow_zone(seen, old) | shadow_zone(seen, plan.sides[..., 0]) | (
        torch.maximum(seen.visible.amax(1, keepdim=True), cover) > 0.05)
    free = 1 - F.max_pool2d(changed.float(), 3, 1, 1)
    below = (ground_mask(seen.horizon) > 0.5).float()
    detail = torch.ones_like(image)
    for region in (below * free, (1 - below) * free):                       # never across the horizon
        near, share = (F.avg_pool2d(x * region, scale, 1, scale // 2) for x in (image, torch.ones_like(image)))
        detail = torch.where(region > 0, image * share / near.clamp_min(1e-3 * share).clamp_min(1e-6), detail)
    return (picture * detail).clamp(0, 1)


def replaced(seen: Observation, plan: Plan) -> Tensor:
    """1 for the objects that get a new look, (B, OBJECTS, 1, 1, 1)."""
    return (seen.present & ~plan.keep)[:, :, None, None, None]


def restore_kept(picture: Tensor, image: Tensor, seen: Observation, plan: Plan) -> Tensor:
    """Put back the pixels of the objects that the plan keeps, in the plan's light. The purpose tolerance in action."""
    if not plan.keep.any():
        return picture
    mask = (seen.visible * (seen.present & plan.keep)[:, :, None, None]).sum(1, keepdim=True).clamp(0, 1)
    gain = (plan.light - seen.light)[:, :3, None, None].exp()
    return torch.lerp(picture, (image * gain).clamp(0, 1), mask)


def visible_parts(cover: Tensor) -> Tensor:
    """What nearer objects leave of each one. cover: (B, N, H, W), far to near."""
    nearer = (1 - cover).flip(1).cumprod(1).flip(1)
    return cover * torch.cat([nearer[:, 1:], torch.ones_like(cover[:, :1])], 1)


def lit(layers: Tensor, plan: Plan) -> Tensor:
    """Light albedo layers (B, OBJECTS, 4, SIZE, SIZE) as the plan says: one gain, and a side that is darker."""
    x = ((torch.arange(SIZE) + 0.5) - plan.bottom[..., 0, None]) / (plan.sides[..., 0, None] / 2)
    shade = shading(x[:, :, None, :], plan.light)[:, :, None]
    gain = plan.light[:, None, :3, None, None].exp()
    return torch.cat([layers[:, :, :3] * shade * gain, layers[:, :, 3:]], 2)
