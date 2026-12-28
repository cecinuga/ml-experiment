"""Scores against the known counterpart of each scene, and the tolerance test.

`transfer_set` draws scenes of source worlds, a bank for every target world, and the true counterparts. The
counterpart shows a typical object of the target world (no individual deviations), because the exact individual cannot
be known; `another_draw` is a second true counterpart with random individuals, the score of a perfect sampler.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import Tensor

from .bank import Bank, Observation, Plan, build_bank, make_plan, observe
from .judge import Judge, alone, measure_box
from .paste import keep_detail, paste
from .tolerance import Tolerances, project
from .worlds import (CROP, OBJECTS, SHADOW, SIZE, VARIETY, Scenes, Worlds, box_sides, draw_layouts, draw_marks,
                     natural_geometry, paint, parts_of, render, _below)

Transfer = Callable[[Tensor, Observation, Plan, Bank], Tensor]   # image, seen, plan, bank -> picture
CHUNK = 32


@dataclass
class TransferSet:
    """Scenes to transfer, and what the result should be."""
    worlds: Worlds
    scenes: Scenes
    target: Tensor                          # (N,) world each scene goes to
    row: Tensor                             # (N,) its row in the bank
    bank: Bank
    image: Tensor                           # (N, 3, SIZE, SIZE)
    visible: Tensor                         # (N, OBJECTS, SIZE, SIZE)
    seen: Observation


def transfer_set(worlds: Worlds, n: int, per_purpose: int, seed: int, source: int | None = None,
                 target: int | None = None) -> TransferSet:
    """n scenes of random worlds, each to be sent to a random other world of the same table. `source` and `target`
    choose the rows of the table instead; the same seed and source give the same scenes, whatever the target."""
    g = torch.Generator().manual_seed(seed)
    sources = torch.randint(0, len(worlds), (n,), generator=g)
    if source is not None:
        sources = torch.full((n,), source)
    targets = (sources + torch.randint(1, len(worlds), (n,), generator=g)) % len(worlds)
    if target is not None:
        targets = torch.full((n,), target)
    scenes = draw_layouts(worlds, sources, g)
    image, visible = render(scenes, worlds)
    return TransferSet(worlds, scenes, targets, targets, build_bank(worlds, torch.arange(len(worlds)), per_purpose, g),
                       image, visible, observe(scenes, worlds, visible, g))


def counterpart(t: TransferSet, tol: Tolerances, jitter: Tensor | None = None) -> Scenes:
    """The scene as the target world would have it, each invariant within its tolerance of the input's true value."""
    s = replace(t.scenes, world=t.target, jitter=torch.zeros_like(t.scenes.jitter) if jitter is None else jitter)
    wanted = natural_geometry(s, t.worlds)[1]
    log_size = project(s.log_size[..., None], wanted[..., None], tol.size)[..., 0]
    size = log_size.exp()[..., None]
    lift = t.worlds.lift[t.target[:, None], s.purpose][..., None] * size * torch.tensor([0.0, 1.0])
    bottom = project(s.bottom / size, (s.anchor - lift) / size, tol.position) * size
    return replace(s, log_size=log_size, bottom=bottom, light=project(s.light, t.worlds.light[t.target], tol.light),
                   log_aspect=t.worlds.log_aspect[t.target[:, None], s.purpose])


def run(transfer: Transfer, t: TransferSet, tol: Tolerances, k: int = 4) -> Tensor:
    """The transferred pictures (N, 3, SIZE, SIZE), in chunks."""
    out = torch.empty_like(t.image)
    with torch.inference_mode():
        for i in range(0, len(out), CHUNK):
            part = slice(i, i + CHUNK)
            seen = Observation(**{f: getattr(t.seen, f)[part] for f in Observation.__dataclass_fields__})
            out[part] = transfer(t.image[part], seen, make_plan(seen, t.bank, t.row[part], tol, k), t.bank)
    return out


def paste_transfer(image: Tensor, seen: Observation, plan: Plan, bank: Bank) -> Tensor:
    return paste(image, seen, plan, bank)[0]


def network_transfer(net: torch.nn.Module, detail: bool = False) -> Transfer:
    """The network alone, or followed by `keep_detail`."""
    def transfer(image: Tensor, seen: Observation, plan: Plan, bank: Bank) -> Tensor:
        picture, cover = net(image, seen, plan, bank)
        return keep_detail(picture, cover, image, seen, plan) if detail else picture
    return transfer


def picture_scores(out: Tensor, t: TransferSet, tol: Tolerances) -> dict[str, float]:
    """Mean absolute error (0-1 colours) where objects are or were, and elsewhere, and what is left of the details.

    shadow_kept, marks_kept: contrast of the new shadows and of the ground's marks in the output, over the true
    contrast (1 is right, 0 is absent). old_shadow: contrast left where only the input had a shadow (0 is right).
    right_world: share of the lone objects that look more like the target world than like any other world.
    sharpness: strength of the edges inside the new objects, over the true one (below 1 is blurred).
    """
    truth = counterpart(t, tol)
    picture, visible = render(truth, t.worlds)
    old, new = t.visible.sum(1, keepdim=True) > 0.05, visible.sum(1, keepdim=True) > 0.05
    where = F.max_pool2d((old | new).float(), 3, 1, 1)
    error = (out - picture).abs().mean(1, keepdim=True)
    ground = _below(t.scenes.horizon).expand_as(where) & (where == 0)

    nothing = replace(truth, present=torch.zeros_like(truth.present), marks=torch.zeros_like(truth.marks))
    plain = render(nothing, t.worlds)[0].mean(1, keepdim=True)
    grey, seen_grey = out.mean(1, keepdim=True), picture.mean(1, keepdim=True)
    shadow_free = render(replace(truth, present=nothing.present), t.worlds)[0].mean(1, keepdim=True)
    in_shadow = ground & (seen_grey < (SHADOW + 0.1) * shadow_free) & (draw_marks(truth) > 0.99)
    was_dark = render(replace(t.scenes, marks=nothing.marks), t.worlds)[0].mean(1, keepdim=True) < (
        SHADOW + 0.1) * render(replace(t.scenes, marks=nothing.marks, present=nothing.present), t.worlds)[0].mean(
        1, keepdim=True)
    lit_now = ground & was_dark & (seen_grey > 0.97 * plain)
    on_mark = ground & (draw_marks(truth) < 0.8) & (seen_grey > 0.97 * shadow_free)

    def contrast(picture_grey: Tensor, mask: Tensor, reference: Tensor) -> Tensor:
        return ((reference - picture_grey) * mask).sum() / (reference * mask).sum()

    inside = F.max_pool2d(new.float(), 3, 1, 1)
    return {
        "objects": ((error * where).sum() / where.sum()).item(),
        "elsewhere": ((error * (1 - where)).sum() / (1 - where).sum()).item(),
        "whole": error.mean().item(),
        "shadow_kept": (contrast(grey, in_shadow, plain) / contrast(seen_grey, in_shadow, plain)).item(),
        "old_shadow": (contrast(grey, lit_now, plain) / (1 - SHADOW)).item(),
        "marks_kept": (contrast(grey, on_mark, plain) / contrast(seen_grey, on_mark, plain)).item(),
        "sharpness": (edges(out, inside) / edges(picture, inside)).item(),
        "right_world": right_world(out, truth, t.worlds),
    }


def edges(picture: Tensor, mask: Tensor) -> Tensor:
    """Mean absolute difference between neighbouring pixels inside mask."""
    dx = (picture[..., 1:] - picture[..., :-1]).abs().mean(1, keepdim=True) * mask[..., 1:]
    dy = (picture[..., 1:, :] - picture[..., :-1, :]).abs().mean(1, keepdim=True) * mask[..., 1:, :]
    return (dx.sum() + dy.sum()) / mask.sum()


def right_world(out: Tensor, truth: Scenes, worlds: Worlds) -> float:
    """Cut every lone object out of the outputs and find which world draws that purpose most like it."""
    sides = box_sides(truth.log_size, truth.log_aspect)
    n, o = alone(truth.bottom, sides, truth.present, 1.0).nonzero(as_tuple=True)
    bottom, sides, purpose = truth.bottom[n, o], sides[n, o], truth.purpose[n, o]
    axis = (torch.arange(CROP) + 0.5) / CROP * 2 - 1
    x = (bottom[:, :1] + axis * sides[:, :1] / 2) / SIZE * 2 - 1
    y = (bottom[:, 1:] + (axis - 1) * sides[:, 1:] / 2) / SIZE * 2 - 1
    grid = torch.stack([x[:, None].expand(-1, CROP, -1), y[:, :, None].expand(-1, -1, CROP)], -1)
    cut = F.grid_sample(out[n], grid, align_corners=False) / truth.light[n, :3, None, None].exp()

    w, p = len(worlds), worlds.kind.shape[1]
    ys, xs = torch.meshgrid(axis, axis, indexing="ij")
    ids = torch.cartesian_prod(torch.arange(w), torch.arange(p))
    albedo, cover = paint(*parts_of(worlds, ids[:, 0], ids[:, 1], torch.zeros(len(ids), worlds.kind.shape[2], 7)),
                          xs.expand(len(ids), CROP, CROP), ys.expand(len(ids), CROP, CROP),
                          torch.full((len(ids), 2), CROP / 2))
    albedo, cover = albedo.unflatten(0, (w, p)), cover.unflatten(0, (w, p))
    right = 0
    for part in torch.arange(len(n)).split(64):
        a, c = albedo[:, purpose[part]], cover[:, purpose[part], None]                       # (W, part, ...)
        distance = ((cut[part] - a).abs() * c).sum((2, 3, 4)) / c.sum((2, 3, 4))
        right += (distance.argmin(0) == truth.world[n[part]]).sum().item()
    return right / len(n)


@torch.inference_mode()
def geometry(judge: Judge, pictures: Tensor, bottom: Tensor, sides: Tensor, use: Tensor) -> tuple[Tensor, Tensor]:
    """What the judge measures for the objects `use` (N, OBJECTS): position (M, 2) in pixels and log size (M,)."""
    mask = torch.cat([judge(p).sigmoid()[:, 0] for p in pictures.split(CHUNK)])
    n, o = use.nonzero(as_tuple=True)
    return measure_box(mask[n], bottom[n, o], sides[n, o])


def measured_gain(pictures: Tensor, truth: Scenes, worlds: Worlds) -> Tensor:
    """The light's log gain (N, 3) read off the bare ground: its colour over the colour the target world's unlit ground
    has at the same pixels. Pixels that hold an object, a shadow or a mark in the true counterpart are left out."""
    bare = replace(truth, present=torch.zeros_like(truth.present), marks=torch.zeros_like(truth.marks))
    unlit = render(replace(bare, light=torch.zeros_like(truth.light)), worlds)[0]
    full, plain = render(truth, worlds)[0], render(bare, worlds)[0]
    use = _below(truth.horizon) & ((full - plain).abs().amax(1, keepdim=True) < 0.01)
    return ((pictures * use).sum((2, 3)).clamp_min(1e-3) / (unlit * use).sum((2, 3)).clamp_min(1e-3)).log()


def tolerance_sweep(transfer: Transfer, judge: Judge, t: TransferSet, values: list[float]) -> list[dict[str, float]]:
    """Ask for each tolerance of size, position and light, and measure how far the outputs moved from the inputs.

    asked: the largest movement allowed (log size; object sizes; log gain). measured: the median movement read off the
    outputs, and p90 its 90th percentile. measured_truth, p90_truth: the same ruler on the true counterparts, which is
    what an obedient model gives, ruler errors included. off: median distance between output and true counterpart.
    off_truth: the same for true pictures of other individuals, the part of `off` that is not disobedience.
    """
    others = VARIETY * torch.randn(t.scenes.jitter.shape, generator=torch.Generator().manual_seed(8))
    in_sides = box_sides(t.scenes.log_size, t.scenes.log_aspect)
    rows = []
    for name in ("size", "position", "light"):
        for value in values:
            tol = Tolerances(**{name: value})
            truth = counterpart(t, tol)
            pictures = (run(transfer, t, tol),
                        *(render(s, t.worlds)[0] for s in (truth, replace(truth, jitter=others))))
            if name == "light":
                got, right, other = (measured_gain(p, truth, t.worlds) for p in pictures)
                before, scale = t.scenes.light[:, :3], 1.0
            else:
                sides = box_sides(truth.log_size, truth.log_aspect)
                use = alone(t.scenes.bottom, in_sides, t.scenes.present) & alone(truth.bottom, sides, truth.present)
                part = 1 if name == "size" else 0
                before = geometry(judge, t.image, t.scenes.bottom, in_sides, use)[part]
                got, right, other = (geometry(judge, p, truth.bottom, sides, use)[part] for p in pictures)
                scale = 1.0 if name == "size" else truth.log_size[use].exp()
            moved, wanted, off, floor = (_distance(a, b) / scale for a, b in (
                (got, before), (right, before), (got, right), (other, right)))
            rows.append({"invariant": name, "asked": value, "measured": moved.median().item(),
                         "measured_truth": wanted.median().item(), "p90": moved.quantile(0.9).item(),
                         "p90_truth": wanted.quantile(0.9).item(), "off": off.median().item(),
                         "off_truth": floor.median().item(), "count": len(off)})
    return rows


def _distance(a: Tensor, b: Tensor) -> Tensor:
    return (a - b).flatten(1).norm(dim=1) if a.dim() > 1 else (a - b).abs()
