"""The command that sends one drawn scene to another world: what its arguments change, and what they must not."""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import infer  # noqa: E402
from wtm.config import ModelCfg  # noqa: E402
from wtm.evaluate import network_transfer, run, transfer_set  # noqa: E402
from wtm.tolerance import Tolerances  # noqa: E402
from wtm.training import UNSEEN_WORLDS, build_model, load_checkpoint  # noqa: E402
from wtm.worlds import SIZE, make_worlds  # noqa: E402

PANEL, BAR, GAP = SIZE * infer.ZOOM, 26, 6          # px: a panel, the title above it, the white after it


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory) -> dict[str, Path]:
    """Untrained networks, saved the way `train` saves them."""
    paths = {}
    for kind in ("token", "field", "judge"):
        torch.manual_seed(0)
        cfg = ModelCfg(kind=kind)
        paths[kind] = tmp_path_factory.mktemp("checkpoints") / f"{kind}.pt"
        torch.save({"model": asdict(cfg), "state": build_model(cfg).state_dict()}, paths[kind])
    return paths


@pytest.fixture
def call(monkeypatch, tmp_path, capsys):
    """Run the script with these arguments; returns its panels, [row][column], and what it printed."""
    def _call(*arguments) -> tuple[list[list[np.ndarray]], str]:
        out = tmp_path / "new folder" / "infer.png"
        monkeypatch.setattr(sys, "argv", ["infer.py", *map(str, arguments), "--out", str(out)])
        infer.main()
        picture = cv2.imread(str(out))
        panels = [[picture[y + BAR:y + BAR + PANEL, x:x + PANEL] for x in range(0, picture.shape[1], PANEL + GAP)]
                  for y in range(0, picture.shape[0], BAR + PANEL + GAP)]
        return panels, capsys.readouterr().out
    return _call


def test_the_picture_is_what_the_network_gives(call, checkpoints):
    """Building the inputs one by one, with a bank of one world, must equal the path that the scores go through."""
    (_, results), text = call(checkpoints["token"], checkpoints["field"], "--seed", 3, "--source", 4, "--world", 12,
                              "--size", 0.1, "--light", "inf", "--k", 2)
    assert "drawn in world 4, sent to world 12" in text
    t = transfer_set(make_worlds(infer.WORLDS, UNSEEN_WORLDS), 1, infer.PER_PURPOSE, 3, 4, 12)
    for kind, panel in zip(("token", "field"), results):
        net = network_transfer(load_checkpoint(checkpoints[kind]), detail=True)
        expected = run(net, t, Tolerances(size=0.1, light=float("inf")), k=2)[0]
        difference = np.abs(panel.astype(int) - infer.zoomed(expected).astype(int))
        assert difference.max() <= 1                                        # rounding: the banks differ in size


def test_world_changes_the_bank_and_never_the_scene(call, checkpoints):
    (first, _), _ = call(checkpoints["token"], "--seed", 1, "--source", 2, "--world", 5)
    (second, _), _ = call(checkpoints["token"], "--seed", 1, "--source", 2, "--world", 6)
    same = [np.array_equal(a, b) for a, b in zip(first, second)]
    assert same[:3] == [True, True, False]                                  # image, seen, bank


def test_thresholds_change_the_plan_and_nothing_before_it(call, checkpoints):
    (strict, _), text = call(checkpoints["token"], "--seed", 1)
    (free, _), free_text = call(checkpoints["token"], "--seed", 1, "--size", "inf", "--position", "inf")
    assert [np.array_equal(a, b) for a, b in zip(strict, free)] == [True, True, True, False]
    assert "x1.00 (world" in text and "x1.00 (world" not in free_text
    assert "the object stays" not in text
    assert "the object stays" in call(checkpoints["token"], "--seed", 1, "--purpose", 0)[1]


def test_a_chosen_world_does_not_move_the_random_draws():
    """The scores of the README come from the random choice: asking for the same worlds must give the same scenes."""
    worlds = make_worlds(6, 0)
    free = transfer_set(worlds, 1, 3, 0)
    chosen = transfer_set(worlds, 1, 3, 0, int(free.scenes.world), int(free.target))
    assert torch.equal(free.image, chosen.image) and torch.equal(free.bank.crop, chosen.bank.crop)
    assert torch.equal(free.target, chosen.target)


@pytest.mark.parametrize("arguments, message", [
    (["--world", "20"], "--world must be 0 to 19"),
    (["--source", "-1"], "--source must be 0 to 19"),
    (["--k", "0"], "--k must be 1 to 30"),
    (["--size", "-0.1"], "can't be negative"),
    (["nowhere.pt"], "not in git"),
])
def test_wrong_arguments_say_what_is_right(call, checkpoints, capsys, arguments, message):
    with pytest.raises(SystemExit):
        call(checkpoints["token"], *arguments)
    assert message in capsys.readouterr().err


def test_the_judge_is_refused(call, checkpoints):
    with pytest.raises(SystemExit, match="makes no pictures"):
        call(checkpoints["judge"])
