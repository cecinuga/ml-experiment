"""Whole runs on toy streets, with everything MLflow stores pointed at a temporary folder."""

from __future__ import annotations

import copy
import os
import re
import signal
from pathlib import Path

import mlflow
import numpy as np
import pytest
import torch
from stwm_utils.config import load_config

import worldswap.tracking as tracking
from worldswap.checkpoint import load_segmenter, load_start_scores
from worldswap.config import Config, TrackCfg
from worldswap.data import Augment, SizeSchedule, TrainBatches
from worldswap.device import pick_precision
from worldswap.losses import LossWeights
from worldswap.model import Segmenter
from worldswap.training import Average, Step, make_optimizer, resumed_config, train

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def own_folder(tmp_path, monkeypatch):
    """Runs write checkpoints, toy photos and the MLflow store relative to the working folder."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    yield
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_tracking_uri(None)


def config(*more: str) -> Config:
    return load_config(None, ["data.synthetic=true", "model.width=0.125", "model.class_width=16", "train.batch=2", "train.sizes=[64]", "train.shares=[1.0]",
                              "train.steps=4", "train.warmup=1", "train.log_every=1", "train.eval_every=4", "train.ckpt_every=2", "train.precision=fp32",
                              "eval.size=64", "eval.preview=4", "run.threads=1", "run.ckpt_dir=ck", "track.system_every=0", "track.log_model=false", *more], Config)


def runs() -> list:
    return mlflow.search_runs(search_all_experiments=True, output_format="list")


def stored(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def test_a_run_fills_its_mlflow_page():
    scores = train(config("track.log_model=true"))
    [run] = runs()
    history = mlflow.MlflowClient().get_metric_history(run.info.run_id, "train/loss")
    assert run.info.status == "FINISHED" and [m.step for m in history] == [1, 2, 3, 4]
    assert run.data.params["train.steps"] == "4" and run.data.params["data.synthetic"] == "True"
    assert {"train/box", "train/cls", "train/dfl", "train/mask", "train/grad_norm", "train/lr", "speed/images_per_s", "val/ap50/car"} <= set(run.data.metrics)
    assert run.data.metrics["val/ap"] == pytest.approx(scores["ap"]) and run.data.tags["precision"] == "fp32"
    files = {f.path for f in mlflow.MlflowClient().list_artifacts(run.info.run_id)}
    assert {"checkpoints", "images"} <= files and "/mlruns/artifacts/" in run.info.artifact_uri
    [model] = mlflow.search_logged_models(output_format="list")
    x = torch.rand(1, 3, 64, 64)
    boxes, *_ = mlflow.pytorch.load_model(model.model_uri)(x)
    ours, names = load_segmenter("ck/best.pt")
    assert set(load_start_scores("ck/best.pt")) == set(names)
    with torch.no_grad():
        raw = ours(x)
        assert torch.allclose(boxes, ours.decode_boxes(raw) * raw.strides[:, None], atol=1e-2)


def test_a_resumed_run_ends_with_the_same_weights(monkeypatch):
    """Ctrl-C in the middle of step 3 of 4: the step is finished, saved, and the rest gives the same bits."""
    train(config())
    whole = stored("ck/last.pt")

    def ctrl_c(self, batches, lr, freeze_backbone=False, run=Step.__call__):
        if self.optimizer.state and next(iter(self.optimizer.state.values()))["step"] == 2:
            os.kill(os.getpid(), signal.SIGINT)
        return run(self, batches, lr, freeze_backbone)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(Step, "__call__", ctrl_c)
        train(config("run.ckpt_dir=ck2"))
    last = Path("ck2/last.pt")
    assert stored(last)["step"] == 3 and sorted(r.info.status for r in runs()) == ["FINISHED", "KILLED"]
    train(resumed_config(last, []), last)
    again = stored(last)
    assert again["step"] == 4
    for part in ("model", "weights"):
        assert all(torch.equal(v, whole[part][k]) for k, v in again[part].items())
    assert [r.info.status for r in runs()] == ["FINISHED"] * 2          # the resumed run went on in its own page


def test_starting_weights_are_scored_before_training():
    train(config())
    train(config("model.init=ck/best.pt", "train.freeze=0.5", "run.ckpt_dir=ck3", "run.name=second"))
    second = next(r for r in runs() if r.info.run_name == "second")
    assert [m.step for m in mlflow.MlflowClient().get_metric_history(second.info.run_id, "val/ap")] == [0, 4]
    assert "best.pt" in second.data.tags["start"]


def test_a_crash_is_marked_as_failed():
    with pytest.raises(FloatingPointError, match="lower train.lr"):
        train(config("loss.box=inf"))
    assert [r.info.status for r in runs()] == ["FAILED"]


def test_the_store_belongs_to_the_repository_unless_told_otherwise(tmp_path, monkeypatch):
    assert tracking.tracking_uri(TrackCfg()) == f"sqlite:///{tmp_path / 'mlruns' / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://server:5000")
    assert tracking.tracking_uri(TrackCfg()) == "http://server:5000"
    assert tracking.tracking_uri(TrackCfg(uri="sqlite:///mine.db")) == "sqlite:///mine.db"


def test_the_store_ignores_itself_in_git(tmp_path):
    tracking.open_experiment(TrackCfg())
    assert (tmp_path / "mlruns" / ".gitignore").read_text() == "*\n"


def one_batch(pack, size=96):
    return TrainBatches(pack, 4, SizeSchedule([size], [1.], 10), Augment(), seed=0, rare=0., plain_from=0)[0]


def stepper(pack, lr=2e-3):
    torch.manual_seed(0)
    model = Segmenter(len(pack.names), width=.125, class_width=16).to(memory_format=torch.channels_last)
    return model, Step(model, make_optimizer(model, lr, .01), LossWeights(), CPU, None, 10.)


def test_a_batch_can_be_learned_by_heart(toy_pack):
    model, step = stepper(toy_pack, 4e-3)
    batch = one_batch(toy_pack)
    losses = [step([batch], 4e-3)["loss"] for _ in range(60)]
    assert np.mean(losses[-5:]) < .45 * losses[0]


def test_loaded_weights_can_learn_more_slowly(toy_pack):
    """body_lr = 0 moves the last class layers and nothing else; 1 is one rate for all, in every parameter once."""
    model, _ = stepper(toy_pack)
    before = copy.deepcopy(dict(model.named_parameters()))
    optimizer = make_optimizer(model, 1e-3, .01, body_lr=0.)
    Step(model, optimizer, LossWeights(), CPU, None, 10.)([one_batch(toy_pack)], 1e-3)
    moved = {name.rsplit(".", 1)[0] for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    assert moved == {f"cls.{k}.2" for k in range(3)}
    assert sorted(id(p) for g in optimizer.param_groups for p in g["params"]) == sorted(id(p) for p in model.parameters())


def test_a_frozen_backbone_does_not_move(toy_pack):
    model, step = stepper(toy_pack)
    before = copy.deepcopy(model.state_dict())
    step([one_batch(toy_pack)], 2e-3, freeze_backbone=True)
    moved = {k.split(".")[0] for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and not moved & set(Segmenter.BACKBONE)
    step([one_batch(toy_pack)], 2e-3)
    assert not torch.equal(next(iter(model.state_dict().values())), next(iter(before.values())))


def test_accumulating_equals_averaging_the_gradients(toy_pack):
    """Two equal batches accumulated give the step that one of them gives."""
    a, step_a = stepper(toy_pack)
    b, step_b = stepper(toy_pack)
    batch = one_batch(toy_pack)
    batch.boxes, batch.labels, batch.photo, batch.slot = (v[:0] for v in (batch.boxes, batch.labels, batch.photo, batch.slot))   # no random points
    first, second = step_a([batch], 2e-3), step_b([batch, copy.deepcopy(batch)], 2e-3)
    assert second["loss"] == pytest.approx(first["loss"], rel=1e-5) and second["grad_norm"] == pytest.approx(first["grad_norm"], rel=1e-4)


def test_the_average_reaches_back_a_ninth_of_the_run():
    """Weights that grow by 1 per step are averaged to about n / 9 steps ago, and never more than 1 / (1 - decay)."""
    model = Segmenter(1, width=.125, class_width=16)
    average, weight = Average(model, .99), next(model.parameters())
    lag = {}
    with torch.no_grad():
        for step in range(2000):
            weight.fill_(float(step))
            average.update(step)
            lag[step] = step - next(average.model.parameters()).flatten()[0].item()
    assert lag[450] == pytest.approx(450 / 10, rel=.15) and lag[1999] == pytest.approx(99, rel=.05)


def test_kept_norms_use_the_statistics_of_the_start(toy_pack):
    model, step = stepper(toy_pack)
    step.keep_norms = True
    before = copy.deepcopy(model.state_dict())
    step([one_batch(toy_pack)], 2e-3)
    changed = {k.rsplit(".", 1)[1] for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert {"weight", "bias"} <= changed and not changed & {"running_mean", "running_var", "num_batches_tracked"}


def test_precision_choices():
    model = Segmenter(1, width=.125, class_width=16)
    before = copy.deepcopy(model.state_dict())
    shape = (1, 3, 64, 64)
    assert pick_precision("bf16", model, CPU, shape, True) is torch.bfloat16 and pick_precision("fp32", model, CPU, shape, True) is None
    assert pick_precision("auto", model, CPU, shape, True) in (None, torch.bfloat16)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="fp64"):
        pick_precision("fp64", model, CPU, shape, True)


def test_bfloat16_gives_nearly_the_same_loss(toy_pack):
    batch, logs = one_batch(toy_pack), []
    for dtype in (None, torch.bfloat16):
        _, step = stepper(toy_pack)
        step.dtype = dtype
        torch.manual_seed(0)
        logs.append(step([batch], 2e-3))
    assert logs[1]["loss"] == pytest.approx(logs[0]["loss"], rel=.03)


def test_wrong_settings_say_what_is_wrong():
    with pytest.raises(SystemExit, match="No checkpoint"):
        resumed_config(Path("nowhere.pt"), [])
    with pytest.raises(SystemExit, match="get_street_data"):
        train(config("data.synthetic=false", "data.train=nowhere", "data.val=nowhere"))
    assert re.search("multiples of 32", str(pytest.raises(ValueError, train, config("train.sizes=[50]")).value))
