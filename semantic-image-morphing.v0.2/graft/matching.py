"""For each cell of A's object, the cell of B's object that plays its part, and the copy of B's cells into A's layout.

Nothing here is trained and nothing is averaged: each cell of the result comes from one place of B, chosen by the
largest similarity. That is the opposite of attention, which mixes all places with learned weights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .features import CELL, Maps, roles

OBJECT = 0.6            # share of a cell that must be object for the cell to be copied: the rim of B shows its background


def cover(mask: Tensor) -> Tensor:
    """Masks (B, 1, H, W) of pixels -> (B, 1, H / 4, W / 4), the share of each cell that is object."""
    return F.avg_pool2d(mask, CELL)


def keep_together(similarity: Tensor, pieces: int) -> Tensor:
    """(rows A, columns A, rows B, columns B) -> the same shape: how well the neighbourhoods match, not only the cells.

    Entry (i, j) becomes the weighted mean of (i + d, j + d) over all shifts d of up to `pieces` cells, the similarity
    of two patches of (2 pieces + 1)^2 cells laid on top of each other. Neighbours in A then share most of their sums,
    and prefer to copy neighbours in B: a stripe arrives as a stripe and not as 4 x 4 crumbs. 0 changes nothing.

    The weights fall linearly to the rim, and rows and columns are summed one after the other: 2 (2 pieces + 1)
    additions of the table instead of (2 pieces + 1)^2.
    """
    for a, b in ((0, 2), (1, 3)):
        total = similarity.clone()
        reach = min(pieces, similarity.shape[a] - 1, similarity.shape[b] - 1)
        for d in range(1, reach + 1):
            weight = 1 - d / (pieces + 1)
            n_a, n_b = similarity.shape[a] - d, similarity.shape[b] - d
            low = total.narrow(a, 0, n_a).narrow(b, 0, n_b)
            low.add_(similarity.narrow(a, d, n_a).narrow(b, d, n_b), alpha=weight)
            high = total.narrow(a, d, n_a).narrow(b, d, n_b)
            high.add_(similarity.narrow(a, 0, n_a).narrow(b, 0, n_b), alpha=weight)
        similarity = total / (pieces + 1)
    return similarity


def match(maps_a: Maps, maps_b: Maps, inside_a: Tensor, inside_b: Tensor, pieces: int | Tensor) -> Tensor:
    """(N, cells of A) int64: for each cell of A, the number of the cell of B to copy, row by row.

    inside_a, inside_b: (N, 1, rows, columns), the share of each cell that is object. pieces: see `keep_together`; one
    number for all pairs or (N,), one each. A cell outside A's object gets the match of the object near it, so that the
    painter sees no hole at the outline.
    """
    a, b = roles(maps_a, inside_a) * (inside_a > 0.5), roles(maps_b, inside_b) * (inside_b > OBJECT)
    allowed = inside_b.flatten(1) > OBJECT
    if not allowed.any(1).all():
        raise ValueError("B's object is too thin: no cell of 4 x 4 pixels lies inside it")
    pieces = torch.as_tensor(pieces).expand(len(a))
    out = []
    for one_a, one_b, ok, p in zip(a, b, allowed, pieces.tolist()):         # one table at a time: 134 MB at 256 pixels
        table = keep_together(torch.einsum("cij,ckl->ijkl", one_a, one_b), p)
        out.append(table.flatten(2).masked_fill_(~ok, -torch.inf).flatten(0, 1).argmax(1))
    return torch.stack(out)


def copy(source: Tensor, chosen: Tensor, layout: tuple[int, int], block: int = 1) -> Tensor:
    """B's map or picture (N, C, rows block, columns block) -> (N, C, layout block): cell i shows the cell chosen[:, i].

    block: numbers along a cell's side. 1 for the maps at a quarter of the resolution, 2 at one half, 4 for a picture.
    """
    cells = F.pixel_unshuffle(source, block) if block > 1 else source
    channels = cells.shape[1]
    moved = cells.flatten(2).gather(2, chosen[:, None].expand(-1, channels, -1)).unflatten(2, layout)
    return F.pixel_shuffle(moved, block) if block > 1 else moved


def mirrored(x: Tensor) -> Tensor:
    """B with its mirror image at its right. A dog that looks to the left can then dress a car that points right."""
    return torch.cat([x, x.flip(3)], 3)
