"""An independent ruler: a small network that finds the objects in a picture, and measures of its answer.

The models must not report their own position and size errors, so a third network, which neither of them ever meets,
marks the object pixels of true and generated pictures alike. It is trained with the drawings' masks: labels are used to
measure, never to train a world-transfer model.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .field_model import UNet
from .worlds import SIZE


class Judge(nn.Module):
    """Pictures (B, 3, SIZE, SIZE) to the logit of "this pixel is an object" (B, 1, SIZE, SIZE)."""

    def __init__(self) -> None:
        super().__init__()
        self.unet = UNet(3, 1, (24, 48, 64))

    def forward(self, image: Tensor) -> Tensor:
        return self.unet(image * 2 - 1)


def measure_box(mask: Tensor, bottom: Tensor, sides: Tensor, margin: float = 0.35) -> tuple[Tensor, Tensor]:
    """Measure the object near each expected box. mask (N, SIZE, SIZE) in 0-1, bottom and sides (N, 2) in pixels.

    Returns the middle of the lower side (N, 2) and the log size (N,), to a fraction of a pixel: a side is the sum of
    the strongest answer in every row or column, which counts soft border pixels by how full they are.
    """
    px = torch.arange(SIZE) + 0.5
    reach = sides * (0.5 + margin) + 1
    centre_y = bottom[:, 1:] - sides[:, 1:] / 2
    near_x = ((px - bottom[:, :1]).abs() < reach[:, :1])[:, None, :]
    near_y = ((px - centre_y).abs() < reach[:, 1:])[:, :, None]
    m = mask * near_x * near_y
    columns, rows = m.amax(1), m.amax(2)
    width, height = columns.sum(1).clamp_min(1e-3), rows.sum(1).clamp_min(1e-3)
    centre = (columns * px).sum(1) / width
    middle = (rows * px).sum(1) / height
    return torch.stack([centre, middle + height / 2], -1), (width * height).log() / 2


def alone(bottom: Tensor, sides: Tensor, present: Tensor, gap: float = 3.0) -> Tensor:
    """Objects that can be measured: whole inside the picture, and at least `gap` pixels from every other box.
    Arguments (B, O, 2), (B, O, 2), (B, O). Returns (B, O) bool."""
    low = torch.stack([bottom[..., 0] - sides[..., 0] / 2, bottom[..., 1] - sides[..., 1]], -1)
    high = torch.stack([bottom[..., 0] + sides[..., 0] / 2, bottom[..., 1]], -1)
    inside = ((low > 0) & (high < SIZE)).all(-1)
    apart = ((low[:, :, None] - high[:, None] > gap) | (low[:, None] - high[:, :, None] > gap)).any(-1)
    same = torch.eye(bottom.shape[1], dtype=torch.bool)[None]
    return present & inside & (apart | same | ~present[:, None]).all(-1)
