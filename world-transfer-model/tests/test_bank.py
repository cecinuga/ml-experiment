"""Tolerances, retrieval and the plan: closed forms with known answers."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from wtm.bank import make_plan, nearest_world, pick
from wtm.tolerance import Tolerances, project, violation
from wtm.worlds import PURPOSES


def test_projection_moves_toward_the_world_and_stops_at_the_tolerance():
    v_in, v_world = torch.tensor([[0.0, 0.0], [1.0, 1.0]]), torch.tensor([[3.0, 4.0], [1.1, 1.0]])
    out = project(v_in, v_world, 0.5)
    assert torch.allclose(out, torch.tensor([[0.3, 0.4], [1.1, 1.0]]))
    assert torch.equal(project(v_in, v_world, 0.0), v_in)
    assert torch.equal(project(v_in, v_world, float("inf")), v_world)


def test_projection_is_the_best_allowed_point():
    g = torch.Generator().manual_seed(0)
    v_in, v_world = torch.randn(1, 3, generator=g), 2 * torch.randn(1, 3, generator=g)
    best = violation(v_world, project(v_in, v_world, 0.7))
    directions = F.normalize(torch.randn(5000, 3, generator=g), dim=1)
    allowed = v_in + 0.7 * torch.rand(5000, 1, generator=g) * directions
    assert (violation(v_world, allowed) >= best - 1e-6).all()


@pytest.mark.parametrize("name", ["size", "position", "light"])
def test_plan_never_exceeds_a_tolerance(transfers, name):
    seen = transfers.seen
    plan = make_plan(seen, transfers.bank, transfers.row, Tolerances(**{name: 0.1}))
    moved = {"size": violation(seen.log_size[..., None], plan.log_size[..., None]),
             "position": violation(seen.bottom, plan.bottom) / plan.log_size.exp(),
             "light": violation(seen.light, plan.light)}
    for key, value in moved.items():
        limit = 0.1 if key == name else 0.0
        assert (value <= limit + 1e-5).all(), key
    assert moved[name].max() > 0.09                                         # and some objects use all of it


def test_retrieval_finds_the_purpose(transfers):
    plan = make_plan(transfers.seen, transfers.bank, transfers.row, Tolerances(), k=1)
    each = transfers.bank.meaning.shape[1] // len(PURPOSES)
    present = transfers.scenes.present
    assert ((plan.index[..., 0] // each == transfers.scenes.purpose)[present]).float().mean() > 0.9


def test_objects_without_an_analogue_are_reported(transfers):
    assert not make_plan(transfers.seen, transfers.bank, transfers.row, Tolerances()).keep.any()
    strange = replace(transfers.seen, meaning=-transfers.seen.meaning)
    assert make_plan(strange, transfers.bank, transfers.row, Tolerances(purpose=0.5)).keep.all()


def test_pick_reads_each_images_own_world():
    values = torch.arange(12).view(2, 6)
    assert pick(values, torch.tensor([1, 0]), torch.tensor([[0, 5], [2, 2]])).tolist() == [[6, 11], [2, 2]]


def test_prompt_finds_its_world():
    keys = torch.eye(4)
    assert nearest_world(torch.tensor([[0.1, 2.0, 0.0, 0.3], [0.0, 0.0, 0.0, 5.0]]), keys).tolist() == [1, 3]
