"""Every command runs, a run reaches MLflow, and its checkpoint can be used."""

from __future__ import annotations

import importlib.util
import json
import sys

import cv2
import pytest
import torch
from conftest import ROOT
from stwm_utils.testing import recorded_runs


def script(name: str):
    """A script of this folder as a module, whatever else has its name."""
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checkpoint(cfg, photos, val_photos, autoencoder):
    from wtm.training import train

    return train(cfg, photos, val_photos, autoencoder)


def test_a_run_reaches_mlflow(cfg, checkpoint):
    run = recorded_runs(cfg.run.tracking_uri)[-1]
    assert run.info.status == "FINISHED"
    assert {"train/loss", "train/colour", "val/colour", "val/shape", "val/light", "val/pose", "val/keep"} <= set(run.data.metrics)
    assert run.data.params["transfer.steps"] == "4"


def test_training_twice_gives_the_same_weights(cfg, checkpoint, photos, val_photos, autoencoder):
    from wtm.training import train

    first = torch.load(checkpoint, weights_only=True)["state"]
    second = torch.load(train(cfg, photos, val_photos, autoencoder), weights_only=True)["state"]
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_a_checkpoint_knows_its_config(checkpoint, cfg):
    from wtm.training import load_checkpoint

    net, saved = load_checkpoint(checkpoint)
    assert saved.model == cfg.model and not net.training and net.purpose.agreement[0] > 0


def test_build_worlds_then_infer(checkpoint, autoencoder, monkeypatch, tmp_path, capsys):
    from wtm import data, pipeline, pretrained

    monkeypatch.setattr(pretrained, "weights", lambda name: pytest.fail("a test must not download weights"))
    build, infer = script("build_worlds"), script("infer")
    monkeypatch.setattr(build, "load_photos", lambda *a, **k: data.load_photos(*a, **k | {"pretrained": False}))
    monkeypatch.setattr(infer, "load_photos", lambda *a, **k: data.load_photos(*a, **k | {"pretrained": False}))
    monkeypatch.setattr(infer, "Autoencoder", lambda **k: autoencoder)
    store, out = tmp_path / "worlds", tmp_path / "infer.png"
    monkeypatch.setattr(sys, "argv", ["build_worlds.py", str(checkpoint), "--out", str(store)])
    build.main()
    assert {p.name for p in store.glob("*.pt")} == {"beach.pt", "city.pt"}
    monkeypatch.setattr(sys, "argv", ["infer.py", str(checkpoint), "--split", "val", "--photo", "1", "--prompt",
                                      "the ocean", "--worlds", str(store), "--out", str(out)])
    infer.main()
    assert "person ->" in capsys.readouterr().out and cv2.imread(str(out)).shape[1] == 4 * (128 + 6)
    assert pipeline.Options().beta > 0


def test_evaluate_answers_every_claim(checkpoint, autoencoder, monkeypatch, tmp_path, capsys):
    from wtm import data, pretrained

    evaluate = script("evaluate")
    monkeypatch.setattr(evaluate, "load_photos", lambda *a, **k: data.load_photos(*a, **k | {"pretrained": False}))
    monkeypatch.setattr(evaluate, "Autoencoder", lambda **k: autoencoder)
    monkeypatch.setattr(evaluate, "Appearance", lambda: pretrained.Appearance(False))
    monkeypatch.setattr(sys, "argv", ["evaluate.py", str(checkpoint), "--scenes", "2", "--threads", "1",
                                      "--out", str(tmp_path / "scores.json")])
    evaluate.main()
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert len(scores) == 8 and all(f"### {title}" in capsys.readouterr().out or title in scores for title in scores)
    assert scores["Matching: best match has the same job"]["purpose"]["all"] > 0


def test_the_sizes_of_the_dataset_are_those_of_the_configs(monkeypatch, tmp_path):
    from wtm.config import load_config

    get = script("get_dataset")
    asked = []
    monkeypatch.setattr(get.shared, "build", lambda *a: asked.append(a))
    for size, limits in get.SIZES.items():
        monkeypatch.setattr(sys, "argv", ["get_dataset.py", size, "--out", str(tmp_path)])
        get.main()
        data = load_config(ROOT / f"configs/{size}.toml").data
        assert (data.train_scenes, data.val_scenes) == (limits["train"], limits["val"])
        assert asked[-1][0] == tmp_path and asked[-1][3] == limits
