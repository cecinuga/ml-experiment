"""The world bank: a world stored as entities outside the model, and the plan it gives for a scene.

A bank row holds what the draft asks of an entity: colours and shape (a cut-out the model encodes), and the semantic
purpose (an embedding, the search key), plus the entity's natural size, proportions and height above the ground. To
change world, change the bank: no weight changes.

`make_plan` takes every decision that has a closed form, so no network has to learn it: which entities of the world
answer to each object (the k nearest by purpose), and where, how big and in what light the result must be
(tolerance.py). The similarity only ranks the entities and never weighs them: a sum weighted by query-key similarities
would be attention, which this project rules out.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import Tensor

from .tolerance import Tolerances, project
from .worlds import (BASE_LOG_SIZE, CROP, EMBED, OBJECTS, PARTS, PURPOSES, STUFF, VARIETY, Scenes, Worlds,
                     box_sides, depth_scale, paint, parts_of)


@dataclass
class Bank:
    """Entities of W worlds, M objects each. Batched only to train on several worlds at once."""
    crop: Tensor                            # (W, M, 4, CROP, CROP) albedo and coverage in the entity's own box
    meaning: Tensor                         # (W, M, EMBED) what the entity is for
    log_size: Tensor                        # (W, M) natural log size at depth 1
    log_aspect: Tensor                      # (W, M)
    lift: Tensor                            # (W, M) natural height above the ground, in object sizes
    stuff: Tensor                           # (W, 2, 4, CROP, CROP) cut-outs of ground and sky
    light: Tensor                           # (W, 4) the world's usual light

    def __getitem__(self, index) -> "Bank":
        return Bank(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


@dataclass
class Observation:
    """What a segmenter and a light estimate tell about an image. The experiments start from here."""
    present: Tensor                         # (B, OBJECTS) bool, far objects first
    meaning: Tensor                         # (B, OBJECTS, EMBED)
    bottom: Tensor                          # (B, OBJECTS, 2)
    anchor: Tensor                          # (B, OBJECTS, 2) contact with the ground
    log_size: Tensor                        # (B, OBJECTS)
    horizon: Tensor                         # (B,)
    light: Tensor                           # (B, 4)
    visible: Tensor                         # (B, OBJECTS, SIZE, SIZE)


@dataclass
class Plan:
    """What the output must be, before any network runs."""
    world: Tensor                           # (B,) row of the bank each image goes to
    index: Tensor                           # (B, OBJECTS, k) bank rows, best first
    keep: Tensor                            # (B, OBJECTS) bool: no analogue within the purpose tolerance, so the
                                            # object stays as it is (paste.py, `restore_kept`)
    bottom: Tensor                          # (B, OBJECTS, 2)
    log_size: Tensor                        # (B, OBJECTS)
    log_aspect: Tensor                      # (B, OBJECTS)
    light: Tensor                           # (B, 4)

    @property
    def sides(self) -> Tensor:
        return box_sides(self.log_size, self.log_aspect)


def build_bank(worlds: Worlds, world: Tensor, per_purpose: int, g: torch.Generator, variety: float = VARIETY) -> Bank:
    """Cut `per_purpose` entities of every purpose out of each world of `world` (W,)."""
    w, p = len(world), len(PURPOSES)
    m = p * per_purpose
    purpose = torch.arange(p).repeat_interleave(per_purpose)
    rows, cols = world[:, None], purpose[None]
    t = ((torch.arange(CROP) + 0.5) / CROP)[:, None]
    top, low = (worlds.stuff[world][:, :, i, :, None, None] for i in (0, 1))
    stuff = (top * (1 - t) + low * t).expand(w, len(STUFF), 3, CROP, CROP)
    stuff = (stuff * (0.03 * torch.randn(w, len(STUFF), 3, 1, 1, generator=g)).exp()).clamp(0, 1)
    own = 0.06 * torch.randn(w, m, 2, generator=g)
    return Bank(crop=cut_out(worlds, rows, cols, variety * torch.randn(w, m, PARTS, 7, generator=g), g),
                meaning=worlds.meaning[rows, cols] + _embedding_noise((w, m), g),
                log_size=BASE_LOG_SIZE[purpose] + worlds.log_size[rows, cols] + own[..., 0],
                log_aspect=worlds.log_aspect[rows, cols] + own[..., 1],
                lift=worlds.lift[rows, cols].expand(w, m),
                stuff=torch.cat([stuff, torch.ones(w, len(STUFF), 1, CROP, CROP)], 2),
                light=worlds.light[world])


def cut_out(worlds: Worlds, world: Tensor, purpose: Tensor, jitter: Tensor, g: torch.Generator,
            damaged: float = 0.35) -> Tensor:
    """Cut-outs (W, M, 4, CROP, CROP) of the individuals jitter (W, M, PARTS, 7) describes, as imperfect as real ones:
    a share `damaged` lost a side (something stood in front), the light was removed with an error of about 8%, and
    pixels carry noise."""
    w, m = jitter.shape[:2]
    axis = (torch.arange(CROP) + 0.5) / CROP * 2 - 1
    y, x = (a.expand(w, m, CROP, CROP) for a in torch.meshgrid(axis, axis, indexing="ij"))
    albedo, cover = paint(*parts_of(worlds, world, purpose, jitter), x, y, torch.full((w, m, 2), CROP / 2))
    side = torch.randint(0, 3, (w, m), generator=g)[..., None, None]
    along = torch.where(side == 0, x, torch.where(side == 1, -x, y))        # lost from the right, the left or below
    kept = 1 - 2 * (0.15 + 0.35 * torch.rand(w, m, 1, 1, generator=g))
    hit = torch.rand(w, m, 1, 1, generator=g) < damaged
    cover = torch.where(hit & (along > kept), 0.0, cover)
    gain = (0.08 * torch.randn(w, m, 3, 1, 1, generator=g)).exp()
    albedo = (albedo * gain + 0.02 * torch.randn(albedo.shape, generator=g)).clamp(0, 1)
    return torch.cat([albedo * (cover > 0)[:, :, None], cover[:, :, None]], 2)


def _embedding_noise(shape: tuple[int, ...], g: torch.Generator) -> Tensor:
    return 0.2 * torch.randn(*shape, EMBED, generator=g) / EMBED ** 0.5


def observe(s: Scenes, worlds: Worlds, visible: Tensor, g: torch.Generator) -> Observation:
    """What an encoder would report about drawn scenes: exact boxes, a light estimate with a 3% error."""
    b = len(s)
    return Observation(present=s.present, bottom=s.bottom, anchor=s.anchor, log_size=s.log_size, horizon=s.horizon,
                       light=s.light + 0.03 * torch.randn(b, 4, generator=g), visible=visible,
                       meaning=worlds.meaning[s.world[:, None], s.purpose] + _embedding_noise((b, OBJECTS), g))


def nearest_world(prompt: Tensor, keys: Tensor) -> Tensor:
    """The world a prompt asks for: the row of `keys` (N, D) most similar to each prompt (..., D), text or image alike,
    as long as both were embedded by the same multi-modal encoder."""
    return (F.normalize(prompt, dim=-1) @ F.normalize(keys, dim=-1).T).argmax(-1)


def make_plan(seen: Observation, bank: Bank, world: Tensor, tol: Tolerances, k: int = 4) -> Plan:
    """Match every object by purpose and settle its geometry and light. world (B,): the bank row of each image."""
    keys = F.normalize(bank.meaning, dim=-1)[world]
    similarity = torch.einsum("bod,bmd->bom", F.normalize(seen.meaning, dim=-1), keys)
    best, index = similarity.topk(k, dim=-1)
    keep = best[..., 0] < 1 - tol.purpose

    def natural(values: Tensor) -> Tensor:
        return pick(values, world, index).mean(-1)                          # plain mean of the k matches

    wanted = natural(bank.log_size) + depth_scale(seen.anchor[..., 1]).log()
    log_size = project(seen.log_size[..., None], wanted[..., None], tol.size)[..., 0]
    log_size = torch.where(keep, seen.log_size, log_size)
    size = log_size.exp()[..., None]
    rise = natural(bank.lift)[..., None] * size
    wanted = seen.anchor - rise * torch.tensor([0.0, 1.0])
    bottom = project(seen.bottom / size, wanted / size, tol.position) * size
    bottom = torch.where(keep[..., None], seen.bottom, bottom)
    return Plan(world, index, keep, bottom, log_size,
                pick(bank.log_aspect, world, index[..., 0]),
                project(seen.light, bank.light[world], tol.light))


def pick(values: Tensor, world: Tensor, index: Tensor) -> Tensor:
    """Bank entries of each image: values (W, M, ...), world (B,), index (B, ...) -> (B, ..., ...)."""
    return values[world.view(-1, *[1] * (index.dim() - 1)), index]
