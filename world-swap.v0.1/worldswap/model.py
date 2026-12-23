"""The segmenter: the only learned part of WorldSwap. Convolutions only, no attention.

It has the shape of YOLOv8-seg, because that is the smallest published real-time instance segmenter
without an attention block (YOLO11-seg and later contain one). The code is written from the published
architecture, not copied, and is checked in two ways: 3,409,968 weights for 80 classes (the published
count, `tests/test_model.py`), and the same outputs as the original when both hold the same weights.

    image (B, 3, H, W)
      -> backbone   strides 8, 16, 32: what is there, at three sizes
      -> neck       down and up again, so that every scale sees detail and context
      -> head       for every cell of the three grids: a box, C class scores, 32 mask coefficients
      -> prototypes 32 maps at stride 4, shared by the whole image

The mask of an object is `sigmoid(coefficients @ prototypes)`: one dot product per object instead of
a mask network per object, which is what makes many objects cheap.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

STRIDES = (8, 16, 32)
BINS = 16           # a box side is a distribution over 0..15 cells (DFL, Li et al. 2020)
PROTOTYPES = 32
PROTO_STRIDE = 4


class Conv(nn.Module):
    """Convolution, batch norm, SiLU: the brick of everything here."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 1, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, bias=False)
        # eps and momentum of the published model: with other values the same weights give other outputs
        self.bn = nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.03)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.bn(self.conv(x)), inplace=True)


class Residual(nn.Module):
    """Two 3x3 convolutions, with a skip connection in the backbone and without one in the neck."""

    def __init__(self, channels: int, skip: bool):
        super().__init__()
        self.conv1 = Conv(channels, channels, 3)
        self.conv2 = Conv(channels, channels, 3)
        self.skip = skip

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.skip else y


class SplitBlock(nn.Module):
    """Cross-stage partial block: half of the channels go through the residual units, and the output of
    every unit is kept and concatenated, so gradients have short paths and few weights do the work."""

    def __init__(self, c_in: int, c_out: int, units: int, skip: bool):
        super().__init__()
        half = c_out // 2
        self.enter = Conv(c_in, 2 * half)
        self.leave = Conv((2 + units) * half, c_out)
        self.units = nn.ModuleList(Residual(half, skip) for _ in range(units))

    def forward(self, x: Tensor) -> Tensor:
        parts = list(self.enter(x).chunk(2, 1))
        for unit in self.units:
            parts.append(unit(parts[-1]))
        return self.leave(torch.cat(parts, 1))


class PyramidPool(nn.Module):
    """Three 5x5 max-pools in a row (5, 9 and 13 cells wide): cheap context, no weights in the pools."""

    def __init__(self, channels: int):
        super().__init__()
        self.enter = Conv(channels, channels // 2)
        self.leave = Conv(channels * 2, channels)

    def forward(self, x: Tensor) -> Tensor:
        maps = [self.enter(x)]
        for _ in range(3):
            maps.append(F.max_pool2d(maps[-1], 5, 1, 2))
        return self.leave(torch.cat(maps, 1))


class Prototypes(nn.Module):
    """32 mask building blocks at stride 4, from the finest neck level."""

    def __init__(self, c_in: int, hidden: int):
        super().__init__()
        self.conv1 = Conv(c_in, hidden, 3)
        self.up = nn.ConvTranspose2d(hidden, hidden, 2, 2)
        self.conv2 = Conv(hidden, hidden, 3)
        self.conv3 = Conv(hidden, PROTOTYPES)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv3(self.conv2(self.up(self.conv1(x))))


def _branch(c_in: int, hidden: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(Conv(c_in, hidden, 3), Conv(hidden, hidden, 3), nn.Conv2d(hidden, c_out, 1))


@dataclass
class Raw:
    """What the network predicts, before any decoding. A = number of cells over the three grids."""

    boxes: Tensor       # (B, A, 4 * BINS) logits of the four side distributions
    scores: Tensor      # (B, A, C) class logits
    coefs: Tensor       # (B, A, PROTOTYPES)
    protos: Tensor      # (B, PROTOTYPES, H / 4, W / 4)
    centres: Tensor     # (A, 2) x, y of the cells, in cells
    strides: Tensor     # (A,) pixels per cell


class Segmenter(nn.Module):
    """classes: number of classes. width: channel multiplier (0.25 = the published "n" size).
    class_width: channels of the class branch; 0 = the published rule, max(P3 channels, min(classes, 100)).
    """

    def __init__(self, classes: int, width: float = 0.25, class_width: int = 0):
        super().__init__()
        self.args = dict(classes=classes, width=width, class_width=class_width)
        c1, c2, c3, c4, c5 = (max(8, int(math.ceil(c * width / 8) * 8)) for c in (64, 128, 256, 512, 1024))
        self.stem = Conv(3, c1, 3, 2)
        self.down2, self.stage2 = Conv(c1, c2, 3, 2), SplitBlock(c2, c2, 1, True)
        self.down3, self.stage3 = Conv(c2, c3, 3, 2), SplitBlock(c3, c3, 2, True)
        self.down4, self.stage4 = Conv(c3, c4, 3, 2), SplitBlock(c4, c4, 2, True)
        self.down5, self.stage5 = Conv(c4, c5, 3, 2), SplitBlock(c5, c5, 1, True)
        self.pool = PyramidPool(c5)
        self.up4, self.up3 = SplitBlock(c5 + c4, c4, 1, False), SplitBlock(c4 + c3, c3, 1, False)
        self.pan3, self.out4 = Conv(c3, c3, 3, 2), SplitBlock(c3 + c4, c4, 1, False)
        self.pan4, self.out5 = Conv(c4, c4, 3, 2), SplitBlock(c4 + c5, c5, 1, False)
        levels = (c3, c4, c5)
        hidden_box, hidden_cls = max(16, c3 // 4, 4 * BINS), class_width or max(c3, min(classes, 100))
        self.box = nn.ModuleList(_branch(c, hidden_box, 4 * BINS) for c in levels)
        self.cls = nn.ModuleList(_branch(c, hidden_cls, classes) for c in levels)
        self.protos = Prototypes(c3, c3)
        self.coef = nn.ModuleList(_branch(c, max(c3 // 4, PROTOTYPES), PROTOTYPES) for c in levels)
        self.register_buffer("bins", torch.arange(BINS, dtype=torch.float32), persistent=False)
        self._init_head(classes)

    BACKBONE = ("stem", "down2", "stage2", "down3", "stage3", "down4", "stage4", "down5", "stage5", "pool")

    def _init_head(self, classes: int) -> None:
        """Start from "boxes about 2 cells wide, about 5 objects per 640 px image" instead of from noise:
        the first steps then do not have to unlearn thousands of confident false positives."""
        for box, cls, stride in zip(self.box, self.cls, STRIDES):
            nn.init.ones_(box[-1].bias)
            nn.init.constant_(cls[-1].bias, math.log(5 / classes / (640 / stride) ** 2))

    def backbone(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Image -> feature maps at strides 8, 16 and 32."""
        p3 = self.stage3(self.down3(self.stage2(self.down2(self.stem(x)))))
        p4 = self.stage4(self.down4(p3))
        return p3, p4, self.pool(self.stage5(self.down5(p4)))

    def neck(self, p3: Tensor, p4: Tensor, p5: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Coarse-to-fine, then fine-to-coarse. Same shapes out as in."""
        up = lambda x, like: F.interpolate(x, size=like.shape[-2:], mode="nearest")
        t4 = self.up4(torch.cat([up(p5, p4), p4], 1))
        n3 = self.up3(torch.cat([up(t4, p3), p3], 1))
        n4 = self.out4(torch.cat([self.pan3(n3), t4], 1))
        return n3, n4, self.out5(torch.cat([self.pan4(n4), p5], 1))

    def forward(self, x: Tensor) -> Raw:
        """x: (B, 3, H, W) RGB in 0-1; H and W are multiples of 32."""
        return self.head(self.neck(*self.backbone(x)))

    def head(self, maps: tuple[Tensor, Tensor, Tensor]) -> Raw:
        flat = lambda branches: torch.cat([b(m).flatten(2) for b, m in zip(branches, maps)], 2).transpose(1, 2)
        centres, strides = cells([m.shape[-2:] for m in maps], maps[0].device)
        return Raw(flat(self.box), flat(self.cls), flat(self.coef), self.protos(maps[0]), centres, strides)

    def decode_boxes(self, raw: Raw) -> Tensor:
        """(B, A, 4) corners x0, y0, x1, y1 in cells: the expected value of each side distribution."""
        sides = raw.boxes.float().unflatten(-1, (4, BINS)).softmax(-1) @ self.bins
        return torch.cat([raw.centres - sides[..., :2], raw.centres + sides[..., 2:]], -1)


def cells(shapes: list[tuple[int, int]], device) -> tuple[Tensor, Tensor]:
    """Centres (A, 2) in cells and strides (A,) of the three grids, in the order the head flattens them."""
    centres, strides = [], []
    for (h, w), s in zip(shapes, STRIDES):
        y, x = torch.meshgrid(torch.arange(h, device=device) + 0.5, torch.arange(w, device=device) + 0.5, indexing="ij")
        centres.append(torch.stack([x.flatten(), y.flatten()], 1))
        strides.append(torch.full((h * w,), float(s), device=device))
    return torch.cat(centres), torch.cat(strides)


def count_parameters(model: nn.Module) -> int:
    """Weights of the model. The published count adds the BINS constants 0..15 of the box decoding."""
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def fuse(model: Segmenter) -> Segmenter:
    """Fold every batch norm into its convolution, in place, for inference: the same function in one
    operation instead of two. The model cannot be trained afterwards."""
    for module in model.modules():
        if isinstance(module, Conv) and isinstance(module.bn, nn.BatchNorm2d):
            conv, bn = module.conv, module.bn
            scale = bn.weight / (bn.running_var + bn.eps).sqrt()
            fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding)
            fused.weight.copy_(conv.weight * scale[:, None, None, None])
            fused.bias.copy_(bn.bias - bn.running_mean * scale)
            module.conv, module.bn = fused.to(conv.weight.device), nn.Identity()
    return model


# ---------------------------------------------------------------- starting from somebody else's weights


def published_order(model: Segmenter) -> list[str]:
    """Our state-dict names in the order of the published YOLOv8-seg checkpoint, whose layers are numbered."""
    order = ["stem", "down2", "stage2", "down3", "stage3", "down4", "stage4", "down5", "stage5", "pool",
             "up4", "up3", "pan3", "out4", "pan4", "out5", "box", "cls", "protos", "coef"]
    names = list(model.state_dict())
    return [n for part in order for n in names if n.split(".")[0] == part]


def load_published(model: Segmenter, tensors: "OrderedDict[str, Tensor]", rows: dict[int, int]) -> list[str]:
    """Copy a published YOLOv8-seg state dict into `model`, matching layers by position.

    rows: {our class index: its row in the 80 published classes}. The last layer of the class branch gets
    only those rows; a class the checkpoint does not know starts silent (zero weights, low bias). Returns the names of
    the tensors that could not be copied because their shape differs (another width).
    """
    source = [(k, v) for k, v in tensors.items() if ".dfl." not in k]
    names = published_order(model)
    if len(source) != len(names):
        raise ValueError(f"the checkpoint has {len(source)} tensors, a YOLOv8-seg model has {len(names)}")
    state, skipped = model.state_dict(), []
    for ours, (_, theirs) in zip(names, source):
        target = state[ours]
        if ours.startswith("cls.") and ours.split(".")[2] == "2" and len(theirs) == 80:
            if theirs.ndim > 1:         # an unknown class starts at its low prior everywhere, not at noise
                target.zero_()
            for mine, row in rows.items():
                target[mine] = theirs[row].to(target.dtype)
        elif target.shape == theirs.shape:
            target.copy_(theirs)
        else:
            skipped.append(ours)
    model.load_state_dict(state)
    return skipped
