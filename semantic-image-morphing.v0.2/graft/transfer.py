"""Two photos and the outlines of their objects in, photo A with its object redrawn out.

Everything runs on a square around each object, scaled to `size` pixels. The result goes back to its place in photo A
at the photo's own resolution, and every pixel outside the outline stays as it was.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import losses
from .features import CELL, Features, Maps, grid
from .matching import OBJECT, copy, cover, match, mirrored
from .painter import Painter

MARGIN = 1.12               # the square around an object is this much larger than its longer side
KEEP, PIECES = 1.0, 5       # the defaults of the two knobs, chosen by eye on dataset/look
BANDS = 4                   # of the pyramid that the slow way changes instead of pixels


@dataclass(frozen=True)
class CutOut:
    """The square around an object."""
    photo: Tensor           # (1, 3, size, size) in [0, 1]
    mask: Tensor            # (1, 1, size, size) in [0, 1]
    box: tuple[int, int, int]                               # left, top and side of the square in the photo, in pixels


def cut_out(photo: np.ndarray, mask: np.ndarray, size: int) -> CutOut:
    """photo: (H, W, 3) uint8 RGB. mask: (H, W) bool. The square is moved into the photo if it sticks out, and is at
    most as large as the photo's short side."""
    if photo.shape[:2] != mask.shape:
        raise ValueError(f"the photo is {photo.shape[1]} x {photo.shape[0]} and its outline {mask.shape[1]} x "
                         f"{mask.shape[0]}")
    if not mask.any():
        raise ValueError("the outline is empty")
    rows, columns = np.where(mask)
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    h, w = mask.shape
    side = max(1, int(min(max(bottom - top, right - left) * MARGIN, h, w)))
    x = int(np.clip((left + right - side) // 2, 0, w - side))
    y = int(np.clip((top + bottom - side) // 2, 0, h - side))
    scale = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    square = cv2.resize(photo[y:y + side, x:x + side], (size, size), interpolation=scale)
    inside = cv2.resize(mask[y:y + side, x:x + side].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return CutOut(torch.from_numpy(square).permute(2, 0, 1)[None].float() / 255, torch.from_numpy(inside)[None, None],
                  (x, y, side))


def paste(photo: np.ndarray, mask: np.ndarray, square: Tensor, box: tuple[int, int, int]) -> np.ndarray:
    """The photo with the pixels of `mask` taken from a redrawn square, (1, 3, size, size) in [0, 1]."""
    x, y, side = box
    new = square[0].clamp(0, 1).permute(1, 2, 0).numpy()
    new = cv2.resize(new, (side, side), interpolation=cv2.INTER_AREA if len(new) > side else cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.6, side / 512))[y:y + side, x:x + side, None]
    out = photo.copy()
    old = photo[y:y + side, x:x + side].astype(np.float32)
    out[y:y + side, x:x + side] = np.clip(old + soft * (new * 255 - old) + 0.5, 0, 255).astype(np.uint8)
    return out


@dataclass(frozen=True)
class Pair:
    """Two objects, described and matched: all that both ways of painting need."""
    a: CutOut
    maps_a: Maps
    b: Tensor               # B and its mirror image, (1, 3, size, 2 size)
    mask_b: Tensor
    maps_b: Maps
    chosen: Tensor          # (1, cells of A)

    @property
    def mosaic(self) -> Tensor:
        """B's cells in A's layout, before any painting: (1, 3, size, size)."""
        return copy(self.b, self.chosen, grid(self.maps_a), CELL)


@torch.inference_mode()
def prepare(features: Features, a: CutOut, b: CutOut, pieces: int = PIECES) -> Pair:
    both, mask_b = mirrored(b.photo), mirrored(b.mask)
    maps_a, maps_b = features(a.photo), features(both)
    return Pair(a, maps_a, both, mask_b, maps_b, match(maps_a, maps_b, cover(a.mask), cover(mask_b), pieces))


@torch.inference_mode()
def paint(painter: Painter, pair: Pair, keep: float = KEEP) -> Tensor:
    """The fast way: one pass. (1, 3, size, size) in [0, 1]; only the inside of A's outline means anything."""
    return painter(pair.a.photo, pair.maps_a, pair.b, pair.maps_b, pair.chosen, torch.tensor([keep])).clamp(0, 1)


def paint_slowly(features: Features, pair: Pair, keep: float = KEEP, steps: int = 60, start: Tensor | None = None,
                 lr: float = 6e-3, seed: int = 0) -> Tensor:
    """The slow way, without any training: change the picture itself, `steps` times, until it looks like B and is
    built like A. The painter learned to guess the answer of this. It starts from the mosaic, or from `start`.

    What changes are the bands of a Laplacian pyramid, so that a step can move a large area at once and not only
    pixels (Kolkin et al., 2019)."""
    torch.manual_seed(seed)
    a, mask = pair.a.photo.clone(), pair.a.mask.clone()             # clones: inference tensors can't enter autograd
    maps_a, maps_b = ({n: m.clone() for n, m in maps.items()} for maps in (pair.maps_a, pair.maps_b))
    chosen, layout = pair.chosen.clone(), grid(maps_a)
    cells = (cover(mask) > 0.5).flatten()
    wanted = {n: copy(maps_b[n], chosen, layout).flatten(2)[..., cells] for n in losses.COPIED}
    of_b = {n: maps_b[n].flatten(2)[..., (_share(pair.mask_b, maps_b[n]) > OBJECT).flatten()] for n in losses.TEXTURES}
    of_a = {n: (_share(mask, maps_a[n]) > 0.5).flatten() for n in losses.TEXTURES}
    object_a, colours_b = (mask > 0.5).flatten(), pair.b.clone().flatten(2)[..., (pair.mask_b > OBJECT).flatten()]
    start = pair.mosaic.clone() if start is None else start.clone()
    bands = [band.requires_grad_() for band in split_bands(torch.lerp(a, start, mask))]
    opt = torch.optim.Adam(bands, lr)
    inside = F.adaptive_avg_pool2d(mask, maps_a["relu4_3"].shape[2:]).flatten() > 0.25
    for _ in range(steps):
        y = torch.lerp(a, join_bands(bands), mask).clamp(0, 1)
        maps_y = features(y)
        loss = sum(losses.angle(maps_y[n].flatten(2)[..., cells, None], wanted[n][..., None]) for n in losses.COPIED)
        loss = loss + 0.5 * losses.textures({n: maps_y[n].flatten(2)[..., of_a[n], None] for n in losses.TEXTURES},
                                            {n: m[..., None] for n, m in of_b.items()})
        loss = loss + 8 * keep * losses.shape({"relu4_3": maps_y["relu4_3"].flatten(2)[..., inside, None]},
                                              {"relu4_3": maps_a["relu4_3"].flatten(2)[..., inside, None]}).mean()
        loss = loss + 2 * losses.colours(y.flatten(2)[..., object_a, None], colours_b[..., None])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.lerp(a, join_bands(bands), mask).clamp(0, 1)


def _share(mask: Tensor, m: Tensor) -> Tensor:
    """The mask at the size of a map: how much of each of its places is object."""
    return F.adaptive_avg_pool2d(mask, m.shape[2:])


def split_bands(x: Tensor) -> list[Tensor]:
    """A picture as details of 1, 2, 4 and 8 pixels and what is left. `join_bands` puts them together again."""
    bands = []
    for _ in range(BANDS):
        small = F.avg_pool2d(x, 2)
        bands.append(x - F.interpolate(small, scale_factor=2, mode="bilinear"))
        x = small
    return [*bands, x]


def join_bands(bands: list[Tensor]) -> Tensor:
    x = bands[-1]
    for band in reversed(bands[:-1]):
        x = band + F.interpolate(x, scale_factor=2, mode="bilinear")
    return x
