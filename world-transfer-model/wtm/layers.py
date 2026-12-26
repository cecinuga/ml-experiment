"""Blocks shared by the two models. Convolutions and per-entity MLPs only: no attention.

`EntityMixer` is the world-transfer step proper: it turns the k entities that the plan retrieved into the code of one
new entity. It is a DeepSets network (an MLP per match, a plain mean, an MLP), so it accepts any k at inference. Every
match counts the same in the mean, nothing scores one against another, and the best match enters once more on its own.
The last layer starts at zero: an untrained mixer copies the best match, which is the paste baseline written in codes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bank import Bank, Observation, Plan, pick
from .worlds import CROP, EMBED, SIZE

SHAPE_CODE, COLOUR_CODE = 32, 24
CODE = SHAPE_CODE + COLOUR_CODE
LUMA = (0.299, 0.587, 0.114)


def mlp(width_in: int, hidden: int, width_out: int, zero: bool = False) -> nn.Sequential:
    last = nn.Linear(hidden, width_out)
    if zero:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Linear(width_in, hidden), nn.GELU(), last)


def _tower(channels: tuple[int, ...], code: int) -> nn.Sequential:
    """Strided convolutions from a CROP x CROP cut-out to a code."""
    layers: list[nn.Module] = []
    for a, b in zip(channels, channels[1:]):
        layers += [nn.Conv2d(a, b, 3, 2, 1), nn.GELU()]
    side = CROP >> (len(channels) - 1)
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(channels[-1] * side * side, code))


class CropEncoder(nn.Module):
    """Cut-outs (N, 4, CROP, CROP), albedo and coverage, to codes (N, CODE): shape first, then colours.

    The shape code only sees the coverage and a standardised grey version, so no colour can hide in it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.shape = _tower((2, 24, 48, 64), SHAPE_CODE)
        self.colour = _tower((4, 24, 32, 32), COLOUR_CODE)
        self.register_buffer("luma", torch.tensor(LUMA).view(1, 3, 1, 1), persistent=False)

    def forward(self, crop: Tensor) -> Tensor:
        cover = crop[:, 3:]
        grey = (crop[:, :3] * self.luma).sum(1, keepdim=True)
        area = cover.sum((2, 3), keepdim=True).clamp_min(1)
        mean = (grey * cover).sum((2, 3), keepdim=True) / area
        spread = (((grey - mean) ** 2 * cover).sum((2, 3), keepdim=True) / area + 1e-4).sqrt()
        relief = (grey - mean) / spread * cover
        return torch.cat([self.shape(torch.cat([cover, relief], 1)),
                          self.colour(torch.cat([crop[:, :3] * cover, cover], 1))], 1)


class EntityMixer(nn.Module):
    """The codes of the retrieved entities (B, O, k, CODE) to the code of the new entity (B, O, CODE)."""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.each = mlp(CODE + EMBED + 1, hidden, hidden)
        self.merge = mlp(hidden + CODE + EMBED, hidden, CODE, zero=True)

    def forward(self, codes: Tensor, meaning: Tensor, aspect: Tensor, query: Tensor) -> Tensor:
        """meaning (B, O, k, EMBED) and aspect (B, O, k): the matches'. query (B, O, EMBED): the input's purpose."""
        difference = meaning - query[:, :, None]
        each = self.each(torch.cat([codes, difference, aspect[..., None]], -1))
        return codes[:, :, 0] + self.merge(torch.cat([each.mean(2), codes[:, :, 0], query], -1))


class ResidualBlock(nn.Module):
    """Two 3 x 3 convolutions as a residual, zero at the start. (A ConvNeXt block has fewer weights, but the backward
    pass of its depthwise convolution made a training step twice as slow on a CPU.)"""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.one, self.two = (nn.Conv2d(width, width, 3, padding=1) for _ in range(2))
        nn.init.zeros_(self.two.weight)
        nn.init.zeros_(self.two.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.two(F.gelu(self.one(F.gelu(self.norm(x)))))


def new_entity_codes(encoder: CropEncoder, mixer: EntityMixer, seen: Observation, plan: Plan, bank: Bank,
                     whole_world: bool = False) -> tuple[Tensor, Tensor]:
    """Codes of the new entities (B, O, CODE) and of ground and sky (B, 2, CODE).

    With whole_world, every object gets the average of the whole bank instead of its own matches: the orderless world
    code of semantic-style-transfer-world-model.v1.0, kept as an ablation.
    """
    w, m = bank.crop.shape[:2]
    codes = encoder(torch.cat([bank.crop, bank.stuff], 1).flatten(0, 1)).unflatten(0, (w, -1))
    objects, stuff = codes[:, :m], codes[plan.world, m:]
    if whole_world:
        b, o = plan.index.shape[:2]
        mean = objects.mean(1)[plan.world, None, None].expand(-1, o, 1, -1)
        return mixer(mean, seen.meaning[:, :, None], torch.zeros(b, o, 1), seen.meaning), stuff
    return mixer(*(pick(v, plan.world, plan.index) for v in (objects, bank.meaning, bank.log_aspect)),
                 seen.meaning), stuff


def contact_map(plan: Plan, seen: Observation) -> Tensor:
    """Where objects meet the ground, (B, 1, SIZE, SIZE): a soft bar as wide as each object, at its anchor."""
    px = torch.arange(SIZE) + 0.5
    width = plan.sides[..., 0]
    u = (px - seen.anchor[..., 0, None]) / (width[..., None] / 2)
    v = (px - seen.anchor[..., 1, None]) / (0.2 * width[..., None] + 1)
    bump = (-(u[..., None, :] ** 2 + v[..., :, None] ** 2)).exp() * seen.present[..., None, None]
    return bump.amax(1, keepdim=True)


def spread(values: Tensor) -> Tensor:
    """One value per image and channel (B, C) to constant maps (B, C, SIZE, SIZE)."""
    return values[:, :, None, None].expand(-1, -1, SIZE, SIZE)
