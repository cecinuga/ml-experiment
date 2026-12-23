"""Every command, run as a user would, on toy data and without the network."""

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from stwm_utils.config import load_config

from worldswap.checkpoint import load_start_scores
from worldswap.classes import STREET_NAMES
from worldswap.config import Config
from worldswap.model import Segmenter
from worldswap.synthetic import toy_photo

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted(p.stem for p in (ROOT / "scripts").glob("*.py"))


@pytest.fixture()
def call(monkeypatch, tmp_path, capsys):
    """call("show_data", "--count", 4) runs that script inside this process, from an empty folder; returns what it printed."""
    monkeypatch.chdir(tmp_path)

    def run(script: str, *args) -> str:
        monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
        importlib.import_module(script).main()
        return capsys.readouterr().out

    return run


@pytest.fixture()
def weights(tmp_path) -> Path:
    torch.manual_seed(0)
    model = Segmenter(len(STREET_NAMES), width=.125, class_width=16)
    torch.save(dict(weights=model.state_dict(), args=model.args, names=list(STREET_NAMES), step=0), tmp_path / "w.pt")
    return tmp_path / "w.pt"


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_has_examples_and_defaults(call, capsys, script):
    with pytest.raises(SystemExit) as stop:
        call(script, "--help")
    text = capsys.readouterr().out
    assert stop.value.code == 0 and "examples:" in text and "default" in text


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.toml")), ids=lambda p: p.stem)
def test_configs_hold_only_known_settings(path):
    cfg = load_config(path, [], Config)
    assert abs(sum(cfg.train.shares) - 1) < 1e-9 and cfg.run.ckpt_dir.startswith("checkpoints/")


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "worlds").glob("*.toml")), ids=lambda p: p.stem)
def test_world_recipes_give_credit_for_every_photo(path):
    """Each photo has its licence and its page on the line above, and none forbids commercial use."""
    lines = path.read_text().splitlines()
    recipe = tomllib.loads(path.read_text())
    credits = [above for above, line in zip(lines, lines[1:]) if line.startswith("photo = ")]
    assert len(credits) == 2 + len(recipe["cutout"])
    assert all(re.fullmatch(r"# CC BY(-SA)? 2\.0, https?://\S*flickr\.com/\S+", c) for c in credits)


def test_the_smoke_run_from_the_command_line(tmp_path):
    """The one test that starts a real process: config file, --set, MLflow store, exit code."""
    done = subprocess.run([sys.executable, ROOT / "scripts/train.py", "--config", ROOT / "configs/smoke.toml", "--set", "train.steps=2",
                           "--set", "train.batch=2", "--set", "model.width=0.125", "--set", "track.log_model=false", "--set", "track.system_every=0"],
                          cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path}/m.db"})
    assert done.returncode == 0, done.stderr
    assert "step 2/2  mask AP" in done.stdout and (tmp_path / "checkpoints/smoke/best.pt").exists() and (tmp_path / "m.db").exists()


def test_show_data(call, toy_pack, tmp_path):
    assert "4 drawn" in call("show_data", "--data", toy_pack.path.parent, "--count", 4, "--size", 64)
    call("show_data", "--data", toy_pack.path.parent, "--class", "car", "--count", 2, "--size", 64, "--out", "cars.jpg")
    assert cv2.imread(str(tmp_path / "cars.jpg")).shape == (48, 256, 3)


def test_evaluate(call, toy_pack, weights, tmp_path):
    out = call("evaluate", weights, "--data", toy_pack.path.parent, "--size", 96, "--picture", "found.jpg")
    assert "12 photos at 96 px" in out and "street lamp" in out and (tmp_path / "found.jpg").exists()
    assert load_start_scores(weights) == {}
    call("evaluate", weights, "--data", toy_pack.path.parent, "--size", 96, "--store")
    start = load_start_scores(weights)
    assert set(start) == set(STREET_NAMES) and all(.15 <= v <= .4 for v in start.values())


def test_build_a_world_and_swap_a_video(call, weights, tmp_path):
    """A recipe with own photos, then a short toy video through the whole program."""
    rng = np.random.default_rng(0)
    cv2.imwrite(str(tmp_path / "forest.png"), rng.integers(0, 255, (160, 160, 3), np.uint8))
    square = "outline = [[0.2, 0.2, 0.8, 0.2, 0.8, 0.8, 0.2, 0.8]]"
    (tmp_path / "tiny.toml").write_text(f"""
[main]
photo = "forest.png"
foliage = [[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]]
[bark]
photo = "forest.png"
box = [0.1, 0.1, 0.4, 0.4]
[[grow]]
concept = "tree"
kind = "tree"
count = 1
height = 160
width = 180
[[cutout]]
concept = "rock"
photo = "forest.png"
{square}
""")
    assert "2 sprites in worlds/tiny.npz" in call("build_world", "tiny.toml")
    writer = cv2.VideoWriter("toy.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    _, image = toy_photo(rng, 0)
    for _ in range(6):
        writer.write(image)
    writer.release()
    out = call("swap_video", "toy.mp4", "--weights", weights, "--world", "worlds/tiny.npz", "--size", 160, "--side-by-side", "--swap", "car=tree", "--start-score", 0, "--start-score", "street lamp=0.2")
    assert "6 frames in outputs/toy-tiny.mp4" in out and "whole frame" in out
    result = cv2.VideoCapture("outputs/toy-tiny.mp4")
    assert result.get(cv2.CAP_PROP_FRAME_COUNT) == 6 and result.get(cv2.CAP_PROP_FRAME_WIDTH) == 640
    with pytest.raises(SystemExit):
        call("swap_video", "toy.mp4", "--weights", weights, "--world", "worlds/tiny.npz", "--swap", "car=dragon")
    with pytest.raises(SystemExit):
        call("swap_video", "toy.mp4", "--weights", weights, "--world", "worlds/tiny.npz", "--start-score", "dragon=0.3")


def test_the_benchmark_measures_a_row(call):
    out = call("benchmark_training", "--toy", "--size", 64, "--batch", 2, "--steps", 3, "--threads", 1, "--row", 3)
    assert "masks at 128 points" in out and "images/s" in out
