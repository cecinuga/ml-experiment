"""Training end to end on drawn pictures, and the settings."""

from __future__ import annotations

import pytest
import torch
from stwm_utils.testing import recorded_runs

from graft.config import load_config
from graft.training import build_painter, load_painter, step_loss, train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """(config, checkpoint, runs) of the smoke config."""
    folder = tmp_path_factory.mktemp("smoke")
    uri = f"sqlite:///{folder}/mlruns/mlflow.db"
    cfg = load_config("configs/smoke.toml", [
        f"data.root={folder}/drawn", f"run.ckpt_dir={folder}/checkpoints", f"run.tracking_uri={uri}", "run.threads=1",
        "data.size=32", "train.steps=4", "train.eval_every=2"])
    return cfg, train(cfg), recorded_runs(uri)


def test_the_run_is_recorded(trained):
    _, _, runs = trained
    assert len(runs) == 1 and runs[0].info.status == "FINISHED"
    for name in ("train/loss", "train/same", "train/copied", "train/grad_norm", "val/loss", "val/mosaic_loss"):
        assert name in runs[0].data.metrics, name


def test_the_checkpoint_gives_the_painter_back(trained):
    cfg, path, _ = trained
    painter, settings = load_painter(path)
    assert path.name == "smoke-seed0.pt" and settings.model.width == cfg.model.width
    assert not painter.training and not any(p.requires_grad for p in painter.parameters())
    assert painter.correct.weight.abs().sum() > 0           # it was 0 before the training


def test_a_few_steps_on_one_batch_lower_the_loss(features, photos):
    cfg = load_config(None, ["model.width=16", "model.blocks=1", "train.pieces_max=0"])
    torch.manual_seed(0)
    painter = build_painter(cfg)
    batch = [photos.repeat(2, 1, 1, 1) * 0.7, photos.repeat(2, 1, 1, 1), photos.flip(3).repeat(2, 1, 1, 1)]
    opt = torch.optim.Adam(painter.parameters(), 2e-3)
    values = []
    for _ in range(12):
        torch.manual_seed(1)
        loss = sum(step_loss(painter, features, batch, 2, cfg).values())
        opt.zero_grad()
        loss.backward()
        opt.step()
        values.append(loss.item())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in painter.parameters())
    assert all(p.grad is None for p in features.parameters())
    assert values[-1] < 0.95 * values[0]


@pytest.mark.parametrize("bad", ["data.size=100", "data.zoom=0", "model.width=6", "train.batch_size=1",
                                 "train.same_share=1"])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        load_config(None, [bad])
