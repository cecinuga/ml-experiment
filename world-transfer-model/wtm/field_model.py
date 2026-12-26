"""Proposal B, Field WTM: a scene is a picture of features, and one convolutional pass repaints it.

    input picture ----------------------------------------------> U-Net -> output picture
    objects -> plan (closed form) -> codes from the world bank -> feature patches, placed at the plan's boxes --^

The network sees the input picture, so what no segmenter reported can survive, and shadows, contacts and borders are
painted together with the objects. The price: nothing is structural. Position, size, light and coherence with the world
are taught by the training inputs (`paste.py`) and by the losses, and can only be checked afterwards.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .bank import Bank, Observation, Plan
from .layers import CODE, CropEncoder, EntityMixer, ResidualBlock, contact_map, new_entity_codes, spread
from .paste import compose, ground_mask, place, replaced, restore_kept
from .worlds import OBJECTS

PATCH = 24                                  # feature channels of a placed entity


class PatchDecoder(nn.Module):
    """Codes (N, CODE) to feature patches (N, PATCH + 1, 16, 16); the last channel is coverage in 0-1."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(CODE, 64 * 16)
        self.steps = nn.ModuleList([nn.Conv2d(64, 48, 3, padding=1), nn.Conv2d(48, 48, 3, padding=1)])
        self.last = nn.Conv2d(48, PATCH + 1, 1)

    def forward(self, code: Tensor) -> Tensor:
        x = F.gelu(self.first(code)).unflatten(1, (-1, 4, 4))
        for conv in self.steps:
            x = F.gelu(conv(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)))
        x = self.last(x)
        cover = x[:, -1:].sigmoid()
        return torch.cat([x[:, :-1] * cover, cover], 1)


class UNet(nn.Module):
    """Three levels of residual blocks, two of them at the lowest one."""

    def __init__(self, channels_in: int, channels_out: int, widths: tuple[int, int, int] = (32, 64, 96)) -> None:
        super().__init__()
        a, b, c = widths
        self.first = nn.Conv2d(channels_in, a, 3, padding=1)
        self.down1, self.to2 = ResidualBlock(a), nn.Conv2d(a, b, 2, 2)
        self.down2, self.to3 = ResidualBlock(b), nn.Conv2d(b, c, 2, 2)
        self.middle = nn.Sequential(ResidualBlock(c), ResidualBlock(c))
        self.up2, self.fine2 = nn.Conv2d(c, b, 1), ResidualBlock(b)
        self.up1, self.fine1 = nn.Conv2d(b, a, 1), ResidualBlock(a)
        self.last = nn.Conv2d(a, channels_out, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        one = self.down1(self.first(x))
        two = self.down2(self.to2(one))
        three = self.middle(self.to3(two))
        two = self.fine2(two + _double(self.up2(three)))
        return self.last(self.fine1(one + _double(self.up1(two))))


def _double(x: Tensor) -> Tensor:
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class FieldWTM(nn.Module):
    """forward(image, seen, plan, bank) -> picture (B, 3, SIZE, SIZE), coverage of all objects (B, 1, SIZE, SIZE)."""

    STUFF_FEATURES = 24

    def __init__(self, whole_world: bool = False) -> None:
        super().__init__()
        self.encoder, self.mixer = CropEncoder(), EntityMixer()
        self.patches = PatchDecoder()
        self.stuff = nn.Linear(CODE, self.STUFF_FEATURES)
        # picture, old coverage, contact, below the horizon, height, old and new light, patches, coverage, stuff
        self.unet = UNet(3 + 1 + 1 + 1 + 1 + 8 + PATCH + 1 + self.STUFF_FEATURES, 4)
        self.whole_world = whole_world

    def forward(self, image: Tensor, seen: Observation, plan: Plan, bank: Bank) -> tuple[Tensor, Tensor]:
        codes, stuff = new_entity_codes(self.encoder, self.mixer, seen, plan, bank, self.whole_world)
        b, size = len(image), image.shape[-1]
        layers = place(self.patches(codes.flatten(0, 1)), plan.bottom.flatten(0, 1), plan.sides.flatten(0, 1), 1)
        layers = layers.unflatten(0, (b, OBJECTS)) * replaced(seen, plan)
        field, cover = compose(torch.zeros(b, PATCH, size, size), layers)
        below = ground_mask(seen.horizon)
        ground, sky = self.stuff(stuff).unbind(1)
        region = ground[:, :, None, None] * below + sky[:, :, None, None] * (1 - below)
        height = ((torch.arange(size) + 0.5) / size)[None, None, :, None].expand(b, 1, size, size)
        out = self.unet(torch.cat([image, seen.visible.sum(1, keepdim=True), contact_map(plan, seen), below, height,
                                   spread(seen.light), spread(plan.light), field, cover, region], 1))
        return restore_kept(out[:, :3].sigmoid(), image, seen, plan), out[:, 3:].sigmoid()
