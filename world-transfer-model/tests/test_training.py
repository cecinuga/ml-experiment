"""Batches, and a smoke run of every kind of network with its record and its checkpoint."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from wtm.config import Config, load_config
from wtm.training import load_checkpoint, make_batch, train
from wtm.worlds import PURPOSES

ROOT = Path(__file__).resolve().parents[1]


def small() -> Config:
    cfg = Config()
    cfg.data.batch_worlds, cfg.data.scenes_per_world = 3, 2
    return cfg


def test_the_plan_of_a_batch_is_the_answer(worlds):
    """Box and light the network must obey are those of the real picture, whatever the input shows."""
    b = make_batch(worlds, small().data, torch.Generator().manual_seed(0), True)
    assert not torch.equal(b.seen.bottom, b.plan.bottom)                    # the input was moved by its fake world
    assert not torch.equal(b.image, b.target)
    ground = b.target[:, :, -1]
    assert ground.std() > 0


def test_lead_is_the_target_object(worlds):
    cfg = small()
    each = cfg.data.bank_per_purpose * len(PURPOSES)
    led = make_batch(worlds, cfg.data, torch.Generator().manual_seed(0), False)
    assert (led.plan.index[..., 0] >= each).all() and (led.plan.index[..., 1:] < each).all()
    cfg.data.follow = 0.0
    alone = make_batch(worlds, cfg.data, torch.Generator().manual_seed(0), False)
    assert (alone.plan.index < each).all() and alone.bank.crop.shape[1] == each
    assert torch.equal(led.target, alone.target)


@pytest.mark.parametrize("kind", ["token", "field", "judge"])
def test_smoke_run(tmp_path, kind):
    cfg = load_config(ROOT / "configs" / "smoke.toml",
                      [f"model.kind={kind}", f"run.ckpt_dir={tmp_path}",
                       f"run.tracking_uri=sqlite:///{tmp_path / 'mlflow.db'}"])
    net = load_checkpoint(train(cfg))
    assert not net.training and all(torch.isfinite(p).all() for p in net.parameters())


def test_bad_values_are_refused():
    with pytest.raises(ValueError, match="model.kind"):
        load_config(None, ["model.kind=diffusion"])
    with pytest.raises(ValueError, match="at least 1"):
        load_config(None, ["train.steps=0"])
