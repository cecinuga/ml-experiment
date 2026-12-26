"""Proposal A, Token WTM: a scene is a list of entities, and the output is painted from the list.

    objects of the input -> plan (closed form) -> codes from the world bank -> one picture per entity -> placed, lit,
    painted far to near over the world's own ground and sky, with a shadow layer

What follows from it:

* Coherence with the world is structural: the decoder receives codes of the bank and nothing about the input's looks.
* Position and size are structural too: an entity is drawn in a unit box, and the plan's box places it. A drawing that
  does not reach the sides of its box is stretched until it does (`fill_box`, at inference).
* Light is applied after the albedo is decoded, with the plan's light.
* What the segmenter did not report cannot appear in the output.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bank import Bank, Observation, Plan
from .layers import CODE, CropEncoder, EntityMixer, contact_map, new_entity_codes, spread
from .paste import compose, ground_mask, lit, place, replaced, restore_kept, spread_stuff
from .worlds import CROP, OBJECTS


class LayerDecoder(nn.Module):
    """Codes (N, CODE) to cut-outs (N, 4, CROP, CROP): albedo and coverage in 0-1."""

    def __init__(self, widths: tuple[int, ...] = (96, 64, 48, 32)) -> None:
        super().__init__()
        self.first = nn.Linear(CODE, widths[0] * 16)
        self.steps = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in zip(widths, widths[1:]))
        self.last = nn.Conv2d(widths[-1], 4, 3, padding=1)

    def forward(self, code: Tensor) -> Tensor:
        x = F.gelu(self.first(code)).unflatten(1, (-1, 4, 4))
        for conv in self.steps:
            x = F.gelu(conv(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)))
        return self.last(x).sigmoid()


class ShadowLayer(nn.Module):
    """Log brightness of the background, (B, 1, SIZE, SIZE), from what stands where and the light. At half size:
    shadows are soft, and a dilated stack there sees 60 pixels."""

    def __init__(self, width: int = 24) -> None:
        super().__init__()
        self.first = nn.Conv2d(4, width, 3, padding=1)
        self.steps = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in (1, 2, 4, 8))
        self.last = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, cover: Tensor, contact: Tensor, below: Tensor, light: Tensor) -> Tensor:
        x = F.avg_pool2d(torch.cat([cover, contact, below, spread(light[:, 3:])], 1), 2)
        x = F.gelu(self.first(x))
        for conv in self.steps:
            x = x + F.gelu(conv(x))
        return F.interpolate(self.last(x), scale_factor=2, mode="bilinear", align_corners=False)


def fill_box(cover: Tensor, bottom: Tensor, sides: Tensor) -> tuple[Tensor, Tensor]:
    """The box to place a drawing in, so that what it covers fills the box asked for. cover (N, CROP, CROP) in 0-1,
    bottom and sides (N, 2). A side is measured as in judge.py: the sum of the strongest answer per column or row.
    A drawing that covers less than a quarter of a side is stretched four times and not more."""
    axis = (torch.arange(CROP) + 0.5) / CROP * 2 - 1
    columns, rows = cover.amax(1), cover.amax(2)
    total = torch.stack([columns.sum(1), rows.sum(1)], -1).clamp_min(1e-3)
    middle = torch.stack([(columns * axis).sum(1), (rows * axis).sum(1)], -1) / total
    filled = (total / CROP).clamp_min(0.25)
    larger = sides / filled
    shift = torch.stack([-middle[:, 0], 1 - middle[:, 1] - filled[:, 1]], -1)
    return bottom + shift * larger / 2, larger


class TokenWTM(nn.Module):
    """forward(image, seen, plan, bank) -> picture (B, 3, SIZE, SIZE), coverage of all objects (B, 1, SIZE, SIZE).
    `image` only serves to put back the objects that the plan keeps: the network reads the input through `seen`."""

    def __init__(self, whole_world: bool = False) -> None:
        super().__init__()
        self.encoder, self.mixer = CropEncoder(), EntityMixer()
        self.decoder, self.shadow = LayerDecoder(), ShadowLayer()
        self.whole_world = whole_world

    def forward(self, image: Tensor, seen: Observation, plan: Plan, bank: Bank) -> tuple[Tensor, Tensor]:
        codes, stuff = new_entity_codes(self.encoder, self.mixer, seen, plan, bank, self.whole_world)
        picture, cover = self.paint(codes, stuff, seen, plan)
        return restore_kept(picture, image, seen, plan), cover

    def paint(self, codes: Tensor, stuff: Tensor, seen: Observation, plan: Plan) -> tuple[Tensor, Tensor]:
        """Decode, light and place entity codes (B, O, CODE) over the ground and sky codes (B, 2, CODE)."""
        b = len(codes)
        cut = self.decoder(torch.cat([codes, stuff], 1).flatten(0, 1)).unflatten(0, (b, -1))
        flat = cut[:, :OBJECTS].flatten(0, 1)
        bottom, sides = plan.bottom.flatten(0, 1), plan.sides.flatten(0, 1)
        if not self.training:                                               # the targets fill their boxes already
            bottom, sides = fill_box(flat[:, 3], bottom, sides)
        layers = place(torch.cat([flat[:, :3] * flat[:, 3:], flat[:, 3:]], 1), bottom, sides).unflatten(0, (b, OBJECTS))
        layers = lit(layers, plan) * replaced(seen, plan)
        cover = 1 - (1 - layers[:, :, 3:]).prod(1)
        dark = self.shadow(cover, contact_map(plan, seen), ground_mask(seen.horizon), plan.light)
        background = spread_stuff(cut[:, OBJECTS:, :3], seen.horizon) * (plan.light[:, :3, None, None] + dark).exp()
        return compose(background, layers)

    def rebuild(self, crops: Tensor) -> Tensor:
        """Encode and decode cut-outs, to train the codes on the bank itself."""
        return self.decoder(self.encoder(crops))
