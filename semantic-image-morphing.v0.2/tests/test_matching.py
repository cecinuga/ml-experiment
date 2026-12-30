"""The matching on pairs whose answer is known."""

from __future__ import annotations

import pytest
import torch

from graft.features import CELL, grid, roles
from graft.matching import copy, cover, keep_together, match, mirrored


def everything(maps):
    return torch.ones(len(maps["relu3_3"]), 1, *grid(maps))


@pytest.mark.parametrize("pieces", [0, 3])
def test_a_photo_matched_with_itself_copies_itself(features, photos, pieces):
    maps = features(photos)
    inside = everything(maps)
    chosen = match(maps, maps, inside, inside, pieces)
    right = (chosen == torch.arange(256)).float().mean()
    assert right > 0.95                                     # at the rim, padding makes some cells twins
    assert (copy(photos, chosen, (16, 16), CELL) - photos).abs().mean() < 0.01


def test_a_part_is_found_where_it_moved(features):
    """A bright disc in A is matched with the bright disc of B, wherever it is."""
    y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    a, b = (((x - cx) ** 2 + (y - cy) ** 2 < 100).float().expand(1, 3, -1, -1) for cx, cy in ((20, 20), (44, 40)))
    maps_a, maps_b = features(a), features(b)
    chosen = match(maps_a, maps_b, everything(maps_a), everything(maps_b), 2)
    centre = chosen[0].view(16, 16)[5, 5].item()
    assert abs(centre // 16 - 10) <= 1 and abs(centre % 16 - 11) <= 1


def test_only_cells_of_the_object_are_copied(features, photos):
    maps = features(photos)
    mask = torch.zeros(2, 1, 64, 64)
    mask[..., 16:48, 8:40] = 1
    inside = cover(mask)
    chosen = match(maps, {n: m.flip(0) for n, m in maps.items()}, everything(maps), inside, 2)
    assert inside.flatten(1).gather(1, chosen).min() == 1


def test_an_object_without_a_whole_cell_is_refused(features, photos):
    maps = features(photos)
    with pytest.raises(ValueError, match="too thin"):
        match(maps, maps, everything(maps), torch.zeros(2, 1, 16, 16), 0)


def test_keep_together_is_the_weighted_sum_over_shifted_pairs():
    torch.manual_seed(0)
    table = torch.rand(6, 5, 7, 4)
    pieces = 2
    slow = torch.zeros_like(table)
    for i, j, k, m in torch.cartesian_prod(*(torch.arange(n) for n in table.shape)).tolist():
        for di in range(-pieces, pieces + 1):
            for dj in range(-pieces, pieces + 1):
                at = i + di, j + dj, k + di, m + dj
                if all(0 <= p < n for p, n in zip(at, table.shape)):
                    slow[i, j, k, m] += (3 - abs(di)) * (3 - abs(dj)) / 81 * table[at]
    assert torch.allclose(keep_together(table, pieces), slow, atol=1e-5)
    assert torch.equal(keep_together(table, 0), table)


def test_larger_pieces_leave_more_neighbours_together(features, photos):
    maps = features(photos)
    inside, other = everything(maps), {n: m.flip(0) for n, m in maps.items()}

    def together(pieces: int) -> float:
        chosen = match(maps, other, inside, inside, pieces).view(2, 16, 16)
        return (chosen[..., 1:] == chosen[..., :-1] + 1).float().mean().item()

    assert together(5) > together(0) + 0.2


def test_copy_moves_blocks_of_every_size():
    source = torch.arange(64.).view(1, 1, 8, 8)
    chosen = torch.tensor([[3, 0, 0, 1]])
    out = copy(source, chosen, (2, 2), 4)
    assert torch.equal(out[0, 0, :4, :4], source[0, 0, 4:, 4:]) and torch.equal(out[0, 0, 4:, 4:], source[0, 0, :4, 4:])
    assert copy(source, torch.zeros(1, 6, dtype=torch.long), (2, 3)).shape == (1, 1, 2, 3)


def test_mirrored_and_roles(features, photos):
    both = mirrored(photos)
    assert torch.equal(both[..., :64], photos) and torch.equal(both[..., 64:].flip(3), photos)
    maps = features(photos)
    f = roles(maps, everything(maps))
    assert f.shape == (2, 768, 16, 16)
    assert torch.allclose(f.norm(dim=1), torch.ones(2, 16, 16), atol=1e-4)
