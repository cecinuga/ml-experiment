"""Batches, and a smoke run of every kind of network with its record and its checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from stwm_utils.testing import recorded_runs
from wtm.bank import build_bank, make_plan, observe
from wtm.config import Config, DataCfg, load_config
from wtm.paste import rough_shadows, shadow_zone
from wtm.training import ANYWHERE, load_checkpoint, make_batch, train
from wtm.worlds import PURPOSES, box_sides, draw_layouts, render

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
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg = load_config(ROOT / "configs" / "smoke.toml",
                      [f"model.kind={kind}", f"run.ckpt_dir={tmp_path}", "run.threads=1", f"run.tracking_uri={uri}"])
    net = load_checkpoint(train(cfg))
    assert not net.training and all(torch.isfinite(p).all() for p in net.parameters())
    [run] = recorded_runs(uri)                                              # what the MLflow page shows of it
    assert run.data.metrics["speed/steps_per_s"] > 0 and run.data.tags["estimated_finish"]
    assert run.data.tags["steps"] == "4/4"
    assert kind in run.data.tags["mlflow.note.content"].lower()


def test_bad_values_are_refused():
    with pytest.raises(ValueError, match="model.kind"):
        load_config(None, ["model.kind=diffusion"])
    with pytest.raises(ValueError, match="at least 1"):
        load_config(None, ["train.steps=0"])


def test_training_inputs_do_not_hold_the_answers_shadows(worlds):
    """Where the target has a shadow, the input must be lit, except under the rough shadows drawn on purpose."""
    cfg = DataCfg(batch_worlds=4, scenes_per_world=4)
    scenes = draw_layouts(worlds, torch.arange(12) % 6, torch.Generator().manual_seed(1))
    image, visible = render(scenes, worlds)
    bare = render(replace(scenes, present=torch.zeros_like(scenes.present)), worlds)[0]
    seen = observe(scenes, worlds, visible, torch.Generator().manual_seed(2))
    shadow = ((image / bare).mean(1, keepdim=True) < 0.7) & (visible.sum(1, keepdim=True) < 0.01)
    zone = shadow_zone(seen, box_sides(scenes.log_size, scenes.log_aspect)[..., 0])
    assert shadow.sum() > 100 and (zone & shadow).sum() > 0.98 * shadow.sum()
    assert zone.float().mean() < 0.5                                        # most of the picture stays as it is

    bank = build_bank(worlds, torch.arange(6), 3, torch.Generator().manual_seed(3))
    plan = make_plan(seen, bank, scenes.world, ANYWHERE)
    shade = rough_shadows(seen, plan, torch.Generator().manual_seed(4))
    assert 0.3 < shade.min() < 0.7 and shade.max() == 1 and (shade == 1).float().mean() > 0.5
    batches = [make_batch(worlds, replace(cfg, fake_shadows=on), torch.Generator().manual_seed(5), True)
               for on in (True, False)]
    assert not torch.equal(batches[0].image, batches[1].image) and torch.equal(batches[0].target, batches[1].target)
