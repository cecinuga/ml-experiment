"""The drawn benchmark: what it says about a scene is what it draws."""

from __future__ import annotations

from dataclasses import replace

import torch

from wtm.judge import alone, measure_box
from wtm.tolerance import Tolerances
from wtm.worlds import box_sides, draw_layouts, make_worlds, natural_geometry, render


def test_same_seed_same_worlds_and_scenes():
    a, b = make_worlds(3, 5), make_worlds(3, 5)
    assert torch.equal(a.colour, b.colour) and torch.equal(a.meaning, b.meaning)
    pictures = [render(draw_layouts(a, torch.arange(3), torch.Generator().manual_seed(1)), a)[0] for _ in range(2)]
    assert torch.equal(*pictures)
    assert pictures[0].min() >= 0 and pictures[0].max() <= 1


def test_drawn_box_is_the_stated_box(worlds):
    s = draw_layouts(worlds, torch.arange(6).repeat(20), torch.Generator().manual_seed(2))
    _, visible = render(s, worlds)
    sides = box_sides(s.log_size, s.log_aspect)
    n, o = alone(s.bottom, sides, s.present).nonzero(as_tuple=True)
    position, log_size = measure_box(visible[n, o], s.bottom[n, o], sides[n, o])
    assert len(n) > 50
    assert (position - s.bottom[n, o]).norm(dim=1).median() < 0.5           # pixels
    assert (log_size - s.log_size[n, o]).abs().median() < 0.05


def test_counterpart_in_the_own_world_is_the_scene_without_individuality(worlds):
    from wtm.evaluate import counterpart, transfer_set

    t = transfer_set(worlds, 8, 1, 3)
    home = replace(t, target=t.scenes.world)
    same = counterpart(home, Tolerances())
    assert torch.equal(same.log_size, t.scenes.log_size) and torch.equal(same.light, t.scenes.light)
    assert torch.allclose(same.bottom, t.scenes.bottom, atol=1e-4)          # divided by the size and multiplied back


def test_infinite_tolerance_takes_the_worlds_habits(transfers):
    from wtm.evaluate import counterpart

    everything = Tolerances(position=float("inf"), size=float("inf"), light=float("inf"))
    s = counterpart(transfers, everything)
    bottom, log_size = natural_geometry(s, transfers.worlds)
    assert torch.allclose(s.log_size, log_size) and torch.allclose(s.bottom, bottom, atol=1e-4)
    assert torch.equal(s.light, transfers.worlds.light[transfers.target])


def test_marks_stay_and_objects_change(transfers):
    from wtm.evaluate import counterpart, picture_scores

    truth = render(counterpart(transfers, Tolerances()), transfers.worlds)[0]
    scores = picture_scores(truth, transfers, Tolerances())
    assert scores["whole"] == 0 and scores["right_world"] == 1
    assert abs(scores["marks_kept"] - 1) < 1e-5 and abs(scores["sharpness"] - 1) < 1e-5
    unchanged = picture_scores(transfers.image, transfers, Tolerances())
    assert unchanged["objects"] > 0.05 and unchanged["right_world"] < 0.5


def test_light_is_read_off_the_ground(transfers):
    from wtm.evaluate import counterpart, measured_gain

    truth = counterpart(transfers, Tolerances(light=0.2))
    gain = measured_gain(render(truth, transfers.worlds)[0], truth, transfers.worlds)
    assert torch.allclose(gain, truth.light[:, :3], atol=0.02)


def test_a_model_that_obeys_is_never_off_the_plan(transfers):
    """Whatever the judge's errors, true pictures must measure as true: here the judge has random weights."""
    from wtm.evaluate import counterpart, tolerance_sweep
    from wtm.judge import Judge

    asked = [Tolerances(size=0.1), Tolerances(position=0.1), Tolerances(light=0.1)]
    answers = iter([render(counterpart(transfers, tol), transfers.worlds)[0] for tol in asked])
    rows = tolerance_sweep(lambda *_: next(answers), Judge(), transfers, [0.1])
    assert [r["invariant"] for r in rows] == ["size", "position", "light"]
    for r in rows:
        assert r["off"] == 0 and r["measured"] == r["measured_truth"]
    assert rows[2]["p90"] < 0.11                                            # the light never moves more than asked
