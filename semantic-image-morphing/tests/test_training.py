"""A smoke run with its record and its checkpoint, and whether the network can learn at all."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from morphing.config import Config, load_config
from morphing.losses import PerceptualDistance
from morphing.training import build_model, load_checkpoint, loss_terms, train
from stwm_utils.testing import recorded_runs

ROOT = Path(__file__).resolve().parents[1]


def smoke(tmp_path, *overrides: str) -> tuple[Config, str]:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    return load_config(ROOT / "configs" / "smoke.toml", [
        f"run.ckpt_dir={tmp_path}", "run.threads=1", f"run.tracking_uri={uri}", f"data.root={tmp_path / 'drawn'}",
        *overrides]), uri


def test_smoke_run(tmp_path):
    cfg, uri = smoke(tmp_path)
    net, kept = load_checkpoint(train(cfg))
    assert kept == cfg and not net.training
    assert all(torch.isfinite(p).all() for p in net.parameters())
    [run] = recorded_runs(uri)
    metrics = run.data.metrics
    assert metrics["train/loss"] == pytest.approx(metrics["train/recon"] + metrics["train/beta"] * metrics["train/kl"],
                                                  rel=1e-5)
    assert metrics["train/beta"] == cfg.loss.beta                           # the last step is long past the warm-up
    assert cfg.train.lr_min < metrics["train/lr"] < 0.2 * cfg.train.lr
    assert {"val/loss", "val/recon", "val/kl", "val/psnr", "val/used_dimensions"} <= set(metrics)
    assert "no posterior collapse" in str(run.data.tags) and "beta-VAE" in run.data.tags["mlflow.note.content"]


def test_a_huge_beta_collapses_and_the_run_says_so(tmp_path, capsys):
    cfg, uri = smoke(tmp_path, "loss.beta=100000", "loss.warmup=0", "train.epochs=30", "train.eval_every=30")
    train(cfg)
    assert "collapsed" in capsys.readouterr().out
    [run] = recorded_runs(uri)
    assert run.data.metrics["val/used_dimensions"] == 0
    assert run.data.tags["gate.no posterior collapse"].startswith("fail")


def test_a_run_that_diverges_stops(tmp_path):
    cfg, uri = smoke(tmp_path, "train.lr=1e30", "train.grad_clip=1e30")
    with pytest.raises(RuntimeError, match="lower train.lr"):
        train(cfg)
    assert recorded_runs(uri)[0].info.status == "FAILED" and not list(tmp_path.glob("*.pt"))


def test_same_seed_same_network(tmp_path):
    states = []
    for name in ("a", "b"):
        cfg, _ = smoke(tmp_path, f"run.name={name}", "train.epochs=2")
        states.append(load_checkpoint(train(cfg))[0].state_dict())
    assert all(torch.equal(a, b) for a, b in zip(states[0].values(), states[1].values()))


def test_it_can_learn_one_batch(drawn):
    """Without the KL divergence the error of a single batch must get close to zero."""
    from morphing.data import Photos, load_all

    torch.manual_seed(0)
    cfg = load_config(None, ["data.image_size=32", "model.latent_dim=16", "model.width=16"])
    x = load_all(Photos(drawn / "val", 32))
    net = build_model(cfg)
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    errors = []
    for _ in range(300):
        loss, terms = loss_terms(net, x, cfg.loss, None, beta=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        errors.append(terms["recon"].item())
    assert errors[-1] < 0.05 * errors[0]


def test_perceptual_term_joins_the_loss_in_the_units_of_the_error():
    torch.manual_seed(0)
    cfg = load_config(None, ["data.image_size=32", "model.latent_dim=6", "model.width=4", "loss.perceptual=0.5"])
    vgg = PerceptualDistance(pretrained=False)
    loss, terms = loss_terms(build_model(cfg), torch.rand(4, 3, 32, 32) * 2 - 1, cfg.loss, vgg, beta=2.0)
    expected = terms["recon"] + 2.0 * terms["kl"] + 0.5 * terms["perceptual"]
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    assert 0 < terms["perceptual"].item() <= 2 * 3 * 32 * 32
    loss.backward()
    assert all(p.grad is None for p in vgg.parameters())


@pytest.mark.parametrize("override, message", [
    ("data.image_size=100", "power of two"), ("loss.warmup=2", "share of the epochs"), ("loss.beta=-1", "negative"),
    ("train.epochs=0", "at least 1"), ("data.crop_area=0", "share of the photo")])
def test_bad_values_are_refused(override, message):
    with pytest.raises(ValueError, match=message):
        load_config(None, [override])


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.toml")), ids=lambda p: p.stem)
def test_every_config_loads(path):
    assert load_config(path).run_name
