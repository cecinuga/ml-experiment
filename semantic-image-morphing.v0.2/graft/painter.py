"""The trained part: from copied patches of B to a picture with the shape of A.

`matching.copy` leaves a mosaic: the right materials in the right places, with a seam around every piece and without
A's lines, such as the edge of a door. The painter repaints it. It is a stack of convolutions that starts at a quarter
of the resolution and doubles it twice, and at each size it gets B's copied features of that size. So it has the fine
texture at hand and needs to invent none. It answers with a correction of the mosaic, and with none at the start.

A enters only as *lines*, never as colours: its deep features after instance normalisation, and its light and dark
after a local contrast normalisation. `keep` scales both. With 0 the painter is blind to A and can only heal the seams,
with 1 it sees every line of A.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .features import CELL, Maps, grid
from .matching import copy

LEAK = 0.2
LUMA = (0.299, 0.587, 0.114)
NEAR = 15                                   # pixels, the window in which light and dark are compared


def light_and_dark(x: Tensor) -> Tensor:
    """Photos (N, 3, H, W) in [0, 1] -> (N, 1, H, W): lighter or darker than the 15 x 15 pixels around, in units of
    the photo's typical difference. It holds lines and folds, and no colour or brightness."""
    luma = (x * torch.tensor(LUMA)[:, None, None]).sum(1, keepdim=True)
    around = F.avg_pool2d(F.pad(luma, (NEAR // 2,) * 4, mode="reflect"), NEAR, 1)
    detail = luma - around
    return detail / (detail.square().mean((2, 3), keepdim=True).sqrt() + 0.02)


def instance_normalised(m: Tensor) -> Tensor:
    """Each channel with mean 0 and spread 1 over the photo. What is left is where a feature is, not how strong: the
    strengths are what style transfer calls the style (Huang and Belongie, 2017)."""
    return (m - m.mean((2, 3), keepdim=True)) / (m.std((2, 3), keepdim=True) + 1e-3)


def unit_size(m: Tensor) -> Tensor:
    """A map with a root mean square of 1. The layers of VGG16 differ in loudness by a factor of 100."""
    return m / m.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-3)


class Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = nn.Conv2d(channels, channels, 3, 1, 1)
        self.second = nn.Conv2d(channels, channels, 3, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.second(F.leaky_relu(self.first(F.leaky_relu(x, LEAK)), LEAK))


class Painter(nn.Module):
    """1.58 million weights with the default width."""

    def __init__(self, width: int = 128, blocks: int = 4, bfloat16: bool = False) -> None:
        super().__init__()
        self.bfloat16 = bfloat16
        half, full = width // 2, width // 4
        # copied relu3_3 and relu4_3 of B, the same two of A as lines, keep
        self.enter_quarter = nn.Conv2d(2 * (256 + 512) + 1, width, 1)
        self.at_quarter = nn.Sequential(*(Residual(width) for _ in range(blocks)))
        self.enter_half = nn.Conv2d(width + 128 + 1, half, 1)               # copied relu2_2, light and dark
        self.at_half = nn.Sequential(Residual(half), Residual(half))
        self.enter_full = nn.Conv2d(half + 64 + 3 + 1, full, 1)             # copied relu1_2, the mosaic, light and dark
        self.at_full = nn.Sequential(Residual(full), Residual(full))
        self.correct = nn.Conv2d(full, 3, 3, 1, 1)
        nn.init.zeros_(self.correct.weight)
        nn.init.zeros_(self.correct.bias)
        self.to(memory_format=torch.channels_last)

    def forward(self, a: Tensor, maps_a: Maps, b: Tensor, maps_b: Maps, chosen: Tensor, keep: Tensor) -> Tensor:
        """a, b: photos (N, 3, H, W) in [0, 1], with their maps. chosen: `matching.match`. keep: (N,) in [0, 1].
        Returns (N, 3, H, W), about in [0, 1]: not clamped, so that a wrong value keeps its gradient."""
        layout = grid(maps_a)
        keep = keep.to(a)[:, None, None, None]
        mosaic = copy(b, chosen, layout, CELL)
        lines = light_and_dark(a) * keep
        quarter = [unit_size(copy(maps_b["relu3_3"], chosen, layout)),
                   unit_size(copy(double(maps_b["relu4_3"]), chosen, layout)),
                   instance_normalised(maps_a["relu3_3"]) * keep, instance_normalised(double(maps_a["relu4_3"])) * keep,
                   keep.expand(-1, 1, *layout)]
        half = [unit_size(copy(maps_b["relu2_2"], chosen, layout, 2)), F.avg_pool2d(lines, 2)]
        full = [unit_size(copy(maps_b["relu1_2"], chosen, layout, CELL)), mosaic * 2 - 1, lines]
        with torch.autocast("cpu", torch.bfloat16, enabled=self.bfloat16):
            h = self.at_quarter(self.enter_quarter(joined(quarter)))
            h = self.at_half(self.enter_half(joined([double(h), *half])))
            h = self.correct(self.at_full(self.enter_full(joined([double(h), *full]))))
        return mosaic + h.float()


def double(m: Tensor) -> Tensor:
    """Every number becomes 2 x 2 equal ones."""
    return F.interpolate(m, scale_factor=2.0)


def joined(maps: list[Tensor]) -> Tensor:
    return torch.cat(maps, 1).contiguous(memory_format=torch.channels_last)
