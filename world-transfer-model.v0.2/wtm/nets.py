"""The one network that learns by gradient descent. Convolutions and a small MLP, no attention.

Everything around it is either solved or already trained. The invariant representation is measured (entities.py,
light.py, pose.py), its purpose is solved for (purpose.py), and the TransformEncoder and the Decoder are a frozen
autoencoder (pretrained.py). What is left to learn is the document's core: z^t and z^i in, the entity out.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from stwm_utils.nn import ConvNeXtBlock, LayerNorm2d
from torch import Tensor, nn

from .pretrained import LATENT_CHANNELS

MAPS = 6                                # what the WTM knows about each cell besides z^t: mask 1, light 3, place 2
EDGE = 0.01                             # a mask is never surer than this, or no gradient could change it
GAIN = 10.0                             # of the outline's change: with 1 a hole of the mask took far longer to close
CONDITION = 13                          # and about the whole entity: light 5, pose of input and reference 6, size 2


class WorldTransfer(nn.Module):
    """The WTM: redraws a reference entity, already laid where the input entity is, under the input's light and pose.

    code: (B, 16, h, w) z^t. alpha: (B, 1, h, w) how much of each cell the reference covers. light: (B, 3, h, w) the
    logarithm of the light that falls on each cell. q: (B, 2, h, w) where the cell lies on the entity, -1 to 1 from edge
    to edge. condition: (B, 13). Returns the latent (B, 16, h, w) of the new entity and what changes in its outline
    (B, 1, h, w), for `corrected`.

    It returns z^t plus a change, and starts with no change at all. Half of the blocks work at half the resolution, which
    is how a cell learns what is on the other side of a hole."""

    def __init__(self, width: int, blocks: int):
        super().__init__()
        self.inlet = nn.Conv2d(LATENT_CHANNELS + MAPS, width, 1)
        # ConvNeXt's block, but with a 3 x 3 depthwise convolution. On a CPU the backward pass of the usual 7 x 7 took 7 to
        # 28 times longer, and so did a dilated 3 x 3 (docs/usage.md, "Speed")
        self.blocks = nn.ModuleList(ConvNeXtBlock(width, expand=2, layer_scale=0.1, kernel=3) for _ in range(blocks))
        self.steer = nn.Sequential(nn.Linear(CONDITION, width), nn.GELU(), nn.Linear(width, 2 * width * blocks))
        self.outlet = nn.Sequential(LayerNorm2d(width), nn.Conv2d(width, LATENT_CHANNELS + 1, 1))
        for last in (self.steer[-1], self.outlet[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, code: Tensor, alpha: Tensor, light: Tensor, q: Tensor, condition: Tensor) -> tuple[Tensor, Tensor]:
        """The sides of the window must be even."""
        x = self.inlet(torch.cat([code, alpha, light, q.clamp(-2, 2)], 1).to(memory_format=torch.channels_last))
        steps = self.steer(condition)[:, :, None, None].chunk(len(self.blocks), 1)
        first = (len(self.blocks) + 2) // 4                         # full size, then half size, then full size again
        last = len(self.blocks) - first
        fine = x
        for n, (block, by) in enumerate(zip(self.blocks, steps)):
            if n == first:
                fine, x = x, F.avg_pool2d(x, 2)
            if n == last:
                x = fine + F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            scale, shift = by.chunk(2, 1)
            x = block(x * (1 + scale) + shift)
        change, outline = self.outlet(x).float().split((LATENT_CHANNELS, 1), 1)
        return code + change, GAIN * outline


def corrected(mask: Tensor, change: Tensor) -> Tensor:
    """The mask (B, 1, n·h, n·w) of a reference, at any resolution, with the WTM's change (B, 1, h, w) of its logit.

    No change gives the very same mask: its fine edge comes from the reference, only the correction is coarse. The result can
    leave 0 to 1 by EDGE. It is not clamped here, because a clamped value has no gradient and could never come back."""
    x = mask.clamp(EDGE, 1 - EDGE).logit()
    by = F.interpolate(change, mask.shape[2:], mode="bilinear", align_corners=False)
    return mask + torch.sigmoid(x + by) - torch.sigmoid(x)
