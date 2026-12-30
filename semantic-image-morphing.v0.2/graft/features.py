"""What a frozen VGG16 sees at every place of a photo, from edges to parts of objects.

It was trained to name ImageNet's 1,000 kinds of things. Here nobody asks it for a name: only its feature maps are
used, and those describe patches of things that it has no name for too. A map at a quarter of the resolution divides a
photo into *cells* of 4 x 4 pixels, the unit in which everything here is matched and copied.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

CELL = 4                                    # pixels, the side of a cell
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)                        # of ImageNet, what VGG16 expects
LAYERS = {3: "relu1_2", 8: "relu2_2", 11: "relu3_1", 13: "relu3_2", 15: "relu3_3", 20: "relu4_2", 22: "relu4_3",
          29: "relu5_3"}                    # the last one only finds objects, see objects.py
PARTS = ("relu3_3", "relu4_3")              # the maps that tell which part of an object a place belongs to

Maps = dict[str, Tensor]                    # {layer: (B, C, H / s, W / s)}, s = 1, 2, 4, 4, 4, 8, 8, 16


class Features(nn.Module):
    """The convolutions of VGG16, frozen: 7.6 million weights up to relu4_3, 7.1 million more up to relu5_3."""

    def __init__(self, pretrained: bool = True, bfloat16: bool = False) -> None:
        """pretrained: torchvision's ImageNet weights (528 MB, downloaded once). False = random ones, for tests."""
        from torchvision.models import VGG16_Weights, vgg16

        super().__init__()
        self.layers = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features[:max(LAYERS) + 1]
        for layer in self.layers:
            if isinstance(layer, nn.ReLU):
                layer.inplace = False       # the map before it would be overwritten while autograd needs it
        self.bfloat16 = bfloat16
        self.register_buffer("mean", torch.tensor(MEAN)[:, None, None])
        self.register_buffer("std", torch.tensor(STD)[:, None, None])
        self.eval().requires_grad_(False).to(memory_format=torch.channels_last)

    def forward(self, x: Tensor, last: str = "relu4_3") -> Maps:
        """Photos (B, 3, H, W) in [0, 1], H and W multiples of 16 -> float32 maps, up to the layer `last`."""
        h, maps = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last), {}
        with torch.autocast("cpu", torch.bfloat16, enabled=self.bfloat16):
            for i, layer in enumerate(self.layers):
                h = layer(h)
                if i in LAYERS:
                    maps[LAYERS[i]] = h
                    if LAYERS[i] == last:
                        break
        return {name: m.float() for name, m in maps.items()}


def pick(maps: Maps, rows: slice) -> Maps:
    """The maps of some photos of a batch."""
    return {name: m[rows] for name, m in maps.items()}


def grid(maps: Maps) -> tuple[int, int]:
    """(rows, columns) of cells."""
    return maps["relu3_3"].shape[2:]


def roles(maps: Maps, inside: Tensor) -> Tensor:
    """(B, 768, H, W) per cell, length 1: what the cell shows *compared with the rest of its object*.

    inside: (B, 1, H, W) in [0, 1], how much of each cell is object. Subtracting the object's mean is what makes a car
    and a dog comparable. Without it every cell of the car is, above all, metal, and has the same nearest cell of the
    dog. With it a headlight is "small, round, unlike the rest", and so is an eye.
    """
    size = grid(maps)
    f = torch.cat([F.normalize(F.interpolate(maps[name], size, mode="bilinear"), dim=1) for name in PARTS], 1)
    mean = (f * inside).sum((2, 3), keepdim=True) / inside.sum((2, 3), keepdim=True).clamp_min(1e-6)
    return F.normalize(f - mean, dim=1)
