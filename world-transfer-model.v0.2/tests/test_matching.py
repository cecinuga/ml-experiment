"""Purposes, the joint selection, and the world store."""

from __future__ import annotations

import itertools

import pytest
import torch
import torch.nn.functional as F

from wtm.matching import joint_selection, top_k
from wtm.store import World, choose_world, k_means, together


def objective(similarity, kind, compat, beta, pick):
    n, rows = len(pick), range(len(pick))
    pairs = sum(compat[kind[i, pick[i]], kind[j, pick[j]]] for i, j in itertools.combinations(rows, 2))
    return float(sum(similarity[i, pick[i]] for i in rows) + beta * 2 / (n - 1) * pairs)


def test_the_gas_station_of_the_document():
    """A car next to a fuel pump, sent to a medieval village. Alone, the car becomes a litter and the pump a hay trough.
    Together, the car becomes a carriage: something has to eat the hay."""
    litter, carriage, trough, well = range(4)
    kind = torch.tensor([[litter, carriage], [trough, well]])
    similarity = torch.tensor([[0.80, 0.78], [0.90, 0.40]])
    compat = torch.zeros(4, 4)
    compat[carriage, trough] = compat[trough, carriage] = 0.8
    compat[litter, trough] = compat[trough, litter] = -0.5
    alone = joint_selection(similarity, kind, compat, beta=0)
    assert kind[0, alone[0]] == litter and kind[1, alone[1]] == trough
    joint = joint_selection(similarity, kind, compat, beta=0.2)
    assert kind[0, joint[0]] == carriage and kind[1, joint[1]] == trough


@pytest.mark.parametrize("seed", range(5))
def test_a_wide_beam_is_exact_and_a_narrow_one_never_better(seed):
    g = torch.Generator().manual_seed(seed)
    similarity = torch.rand(5, 4, generator=g).sort(1, descending=True)[0]
    kind = torch.randint(0, 6, (5, 4), generator=g)
    compat = torch.rand(6, 6, generator=g) * 2 - 1
    compat = (compat + compat.T) / 2
    best = max(objective(similarity, kind, compat, 0.5, p) for p in itertools.product(range(4), repeat=5))
    wide, greedy = (joint_selection(similarity, kind, compat, 0.5, beam) for beam in (4 ** 5, 1))
    assert objective(similarity, kind, compat, 0.5, wide) == pytest.approx(best, abs=1e-5)
    assert objective(similarity, kind, compat, 0.5, greedy) <= best + 1e-5


def test_without_relations_everyone_gets_its_best_match():
    similarity = torch.rand(7, 5).sort(1, descending=True)[0]
    assert joint_selection(similarity, torch.zeros(7, 5, dtype=torch.long), torch.ones(1, 1), 0).tolist() == [0] * 7


def test_top_k_only_offers_what_is_allowed():
    keys = F.normalize(torch.rand(10, 8), dim=1)
    allowed = torch.zeros(1, 10, dtype=torch.bool)
    allowed[0, [2, 5]] = True
    similarity, index = top_k(keys[:1], keys, allowed, 3)
    assert set(index[0, :2].tolist()) == {2, 5} and similarity[0, 2] == float("-inf")


def test_purpose_depends_on_the_surroundings(net, photos):
    """The same thing among other things has another purpose; the same scene twice has the same."""
    e = photos.entities[photos.entities.scene == 0]
    before = net.purpose(e)
    assert torch.allclose(before.norm(dim=1), torch.ones(len(e)), atol=1e-5)
    other = photos.entities[photos.entities.scene == len(photos.world) - 1]
    look = other.look.clone()
    look[0] = e.look[0]
    moved = type(e)(**(vars(other) | {"look": look}))
    assert (net.purpose(moved)[0] - before[0]).norm() > 0.05
    assert torch.equal(net.purpose(e), before)


def test_height_decides_between_things_that_look_alike(net, photos):
    """A region at the top of the picture finds one at the top."""
    e = photos.entities[photos.entities.scene == 0]
    copies = type(e)(**(vars(e) | {"box": e.box.clone(), "look": e.look[:1].expand_as(e.look)}))
    copies.box[:, 1], copies.box[:, 3] = torch.linspace(0, 0.8, len(e)), torch.linspace(0.2, 1, len(e))
    similarity = (net.purpose(copies) @ net.purpose(copies).T)[0]
    assert (similarity[:-1] > similarity[1:]).all()


def test_purpose_finds_what_surroundings_and_looks_share(photos):
    """In the drawn worlds a car always stands on a road and a boat on sand: perfectly predictable."""
    from wtm.purpose import Purpose

    agreement = Purpose(4).fit(photos.entities)
    assert agreement[0] > 0.9 and (agreement[:-1] >= agreement[1:] - 1e-6).all() and agreement.max() <= 1 + 1e-5


def test_together_knows_friends_strangers_and_crowds():
    kind = torch.tensor([0, 1] * 20 + [2, 2] * 20)
    scene = torch.arange(40).repeat_interleave(2)
    table = together(kind, scene, 3)
    assert table[0, 1] > 0.9 and table[0, 2] < -0.2 and table[2, 2] > 0.9 and table[0, 0] < 0
    assert torch.equal(table, table.T)


def test_k_means_separates_what_is_apart():
    centres = F.normalize(torch.eye(6)[:3], dim=1)
    x = F.normalize(centres.repeat_interleave(10, 0) + 0.05 * torch.randn(30, 6, generator=torch.Generator().manual_seed(0)), dim=1)
    label = k_means(x, 3, torch.Generator().manual_seed(0))
    assert len(set(label.tolist())) == 3 and all(len(set(label[i:i + 10].tolist())) == 1 for i in (0, 10, 20))


def test_a_world_is_a_file(worlds, tmp_path):
    world = worlds["city"]
    world.save(tmp_path / "city.pt")
    again = World.load(tmp_path / "city.pt")
    assert again.names == world.names and torch.equal(again.value, world.value) and again.words == world.words


def test_a_prompt_finds_its_world(worlds, val_photos):
    homes = list(worlds.values())
    assert choose_world(homes, "a street with cars")[0][0] == "city"
    assert choose_world(homes, "Sandy OCEAN")[0][0] == "beach"
    with pytest.raises(ValueError, match="Try other words"):
        choose_world(homes, "zzz")
    for number in range(len(val_photos.world)):
        assert choose_world(homes, look=val_photos.look[number])[0][0] == val_photos.worlds[val_photos.world[number]]
