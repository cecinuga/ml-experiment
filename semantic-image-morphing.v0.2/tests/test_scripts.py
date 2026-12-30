"""The scripts from their arguments to the files they write, and their options against docs/usage.md."""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from stwm_utils.data import read_image, write_image
from stwm_utils.testing import recorded_runs, texture

import evaluate
import transfer
from graft.config import load_config
from graft.features import Features
from graft.training import build_painter

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A folder with two photos, their outlines, a small dataset part and an untrained checkpoint. VGG16 is random."""
    cfg = load_config(None, ["model.width=16", "model.blocks=1"])
    torch.manual_seed(0)
    torch.save({"config": asdict(cfg), "step": 0, "val": {}, "state": build_painter(cfg).state_dict()},
               tmp_path / "painter-seed0.pt")
    for i, name in enumerate(["car_1", "car_2", "dog_3", "teddy-bear_4"]):
        write_image(tmp_path / "data" / "look" / f"{name}.jpg", texture(120, 160, i))
        mask = np.zeros((120, 160, 3), np.uint8)
        cv2.circle(mask, (80, 60), 50, (255, 255, 255), -1)
        write_image(tmp_path / "data" / "look" / f"{name}.png", mask)
    for module in (transfer, evaluate):
        monkeypatch.setattr(module, "Features", lambda pretrained=False, bfloat16=False: Features(False, bfloat16))
    return tmp_path


def run(module, *arguments, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["script", *map(str, arguments)])
    module.main()


def test_transfer_writes_a_photo_as_large_as_a(world, monkeypatch, capsys):
    look = world / "data" / "look"
    run(transfer, "--a", look / "car_1.jpg", "--b", look / "dog_3.jpg", "--mask-a", look / "car_1.png", "--box-b",
        "30,10,130,110", "--checkpoint", world / "painter-seed0.pt", "--size", 64, "--out", world / "out.png",
        "--sheet", world / "sheet.png", monkeypatch=monkeypatch)
    a, out = read_image(look / "car_1.jpg"), read_image(world / "out.png")
    outside = read_image(look / "car_1.png").max(2) == 0
    outside = cv2.erode(outside.astype(np.uint8), np.ones((9, 9))) > 0
    assert out.shape == a.shape and np.array_equal(out[outside], a[outside])
    assert np.abs(out[~outside].astype(int) - a[~outside]).mean() > 10
    assert read_image(world / "sheet.png").shape == (384 + 8, 4 * 388 + 4, 3)
    assert "wrote" in capsys.readouterr().out


def test_the_slow_way_needs_no_checkpoint(world, monkeypatch):
    look = world / "data" / "look"
    monkeypatch.setattr(transfer, "paint_slowly", lambda features, pair, keep: pair.mosaic * 0)
    run(transfer, "--a", look / "car_1.jpg", "--b", look / "dog_3.jpg", "--whole-a", "--whole-b", "--slow", "--size", 64,
        "--checkpoint", world / "missing.pt", "--out", world / "out.png", monkeypatch=monkeypatch)
    assert read_image(world / "out.png")[:, 20:140].max() == 0


@pytest.mark.parametrize("wrong", [["--keep", "2"], ["--size", "100"], ["--checkpoint", "missing.pt"],
                                   ["--box-a", "1,2,3"], ["--mask-a", "missing.png"]])
def test_transfer_refuses_what_it_cannot_use(world, monkeypatch, wrong):
    look = world / "data" / "look"
    with pytest.raises(SystemExit) as stopped:
        run(transfer, "--a", look / "car_1.jpg", "--b", look / "dog_3.jpg", "--whole-b", "--checkpoint",
            world / "painter-seed0.pt", *wrong, monkeypatch=monkeypatch)
    assert stopped.value.code != 0


def test_evaluate_writes_a_table_a_sheet_and_a_run(world, monkeypatch, capsys):
    uri = f"sqlite:///{world}/mlruns/mlflow.db"
    run(evaluate, world / "painter-seed0.pt", "--dataset", world / "data", "--part", "look", "--slow", 0, "--size", 64,
        "--out", world / "scores", "--tracking-uri", uri, monkeypatch=monkeypatch)
    with (world / "scores" / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * 6 and all(r["a"] != r["b"] for r in rows)
    same = [float(r["lines"]) for r in rows if r["way"] == "A as it is"]
    assert min(same) > 0.999
    assert (world / "scores" / "look.jpg").exists()
    metrics = recorded_runs(uri)[0].data.metrics
    assert metrics["look/A as it is/texture"] == pytest.approx(0) and "look/painter seed0 keep 0.5/lines" in metrics
    assert "look, all pairs: 4" in capsys.readouterr().out


@pytest.mark.parametrize("script", ["get_dataset", "train", "transfer", "evaluate"])
def test_every_option_is_in_the_usage_guide(script):
    options = set(re.findall(r'"(--[a-z][\w-]*)', (ROOT / "scripts" / f"{script}.py").read_text("utf-8")))
    options |= {f"--{o}-{n}" for o in ("mask", "box", "whole") for n in "ab"} if script == "transfer" else set()
    guide = (ROOT / "docs" / "usage.md").read_text("utf-8")
    section = next(s for s in guide.split("\n## ") if f"`{script}.py`" in s.splitlines()[0])
    missing = {o for o in options if not o.endswith("-") and f"`{o}" not in section}
    assert not missing
