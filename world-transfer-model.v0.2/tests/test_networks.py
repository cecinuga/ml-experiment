"""The networks: what they are made of, what they can't see, and that every part of them learns."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from wtm.config import Config, TransferCfg, load_config
from wtm.light import grid, to_srgb
from wtm.losses import light_gap
from wtm.nets import WorldTransfer, corrected
from wtm.pose import pose_error
from wtm.pretrained import Appearance, Autoencoder, half_precision
from wtm.training import Networks, batch_losses, make_batch, sample, stands, weigh

ROOT = Path(__file__).resolve().parents[1]


def test_no_attention_and_no_transformer_anywhere():
    """Neither in the source nor in the layers, the pretrained ones included."""
    for path in (ROOT / "wtm").glob("*.py"):
        code = re.sub(r'""".*?"""|#.*', "", path.read_text("utf-8"), flags=re.S)
        assert not re.search(r"softmax|attention|MultiheadAttention|nn\.Transformer", code, re.I), path
    allowed = (nn.Conv2d, nn.Linear, nn.GELU, nn.ReLU, nn.ReLU6, nn.BatchNorm2d, nn.Upsample, nn.Dropout)
    for net in (Networks(Config().model), Appearance(False), Autoencoder(False)):
        for layer in net.modules():
            if not list(layer.children()) and layer.__module__.startswith("torch.nn") and not isinstance(layer, nn.Identity):
                assert isinstance(layer, allowed), type(layer)


@pytest.mark.parametrize("size, millions", [("toy", 0.46), ("medium", 1.57), ("big", 6.38)])
def test_the_sizes_are_what_the_readme_says(size, millions):
    net = Networks(load_config(ROOT / f"configs/{size}.toml").model)
    assert sum(p.numel() for p in net.wtm.parameters()) / 1e6 == pytest.approx(millions, rel=0.03)


def test_the_toy_config_is_the_default():
    assert load_config(ROOT / "configs/toy.toml") == Config()


def test_untrained_the_wtm_changes_nothing():
    code, alpha = torch.randn(1, 16, 16, 16), torch.zeros(1, 1, 16, 16)
    alpha[..., 4:12, 4:12] = 0.7
    latent, change = WorldTransfer(32, 4)(code, alpha, torch.randn(1, 3, 16, 16), torch.zeros(1, 2, 16, 16), torch.randn(1, 13))
    fine = (torch.rand(1, 1, 64, 64) > 0.5).float()
    assert torch.equal(latent, code) and torch.allclose(corrected(fine, change), fine, atol=1e-6)


def test_the_wtm_can_add_to_an_outline_and_take_away():
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., :16] = 1
    change = torch.zeros(1, 1, 8, 8, requires_grad=True)
    corrected(mask, change).sum().backward()
    assert (change.grad > 0).all()                                      # where the mask is 0, and where it is 1
    shape = corrected(mask, torch.full((1, 1, 8, 8), 20.0))
    assert shape.min() > 0.98 and corrected(mask, torch.full((1, 1, 8, 8), -20.0)).max() < 0.02


def test_the_empty_part_of_a_mask_has_no_say_in_its_pose():
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., 8:24, 4:12] = 1
    q = grid(8, 8, mask)[None]
    emptied = corrected(mask, torch.where(F.max_pool2d(mask, 12, 4, 4) > 0, 0.0, -20.0))
    assert emptied.min() < 0
    assert torch.allclose(stands(emptied, q), stands(mask, q), atol=1e-4)
    # a network that takes everything away gets no pose, and no infinite loss
    nothing = corrected(mask, torch.full((1, 1, 8, 8), -20.0))
    assert pose_error(stands(nothing, q), torch.tensor([[1.0, 0.0, 1.0]])).item() < 3


@pytest.fixture
def problem(cfg, photos, autoencoder):
    """Fresh networks, and a batch of entities to put back."""
    torch.manual_seed(0)
    net = Networks(cfg.model)
    g = torch.Generator().manual_seed(0)
    return net, make_batch(autoencoder, *sample(photos, 12, 0.3, g), TransferCfg(), True, g)


def test_the_light_loss_measures_the_picture(autoencoder):
    """0 for the right light, log 2 for light that is twice as strong, whatever the colours."""
    torch.manual_seed(0)
    colour = torch.rand(3, 3, 8, 8) * 0.4 + 0.05                                   # linear RGB of 8 x 8 cells
    q, alpha = grid(8, 8, colour).expand(3, -1, -1, -1), torch.ones(3, 1, 8, 8)
    for strength, gap in ((1, 0), (2, math.log(2))):
        latent = autoencoder.encode(to_srgb(colour * strength).repeat_interleave(8, 2).repeat_interleave(8, 3))
        assert light_gap(latent, colour, alpha, q, autoencoder) == pytest.approx([gap] * 3, abs=0.02)


def test_a_batch_puts_every_entity_back_and_into_another_place(problem):
    _, tasks = problem
    assert sum(len(t.code) for t in tasks if t.truth) == sum(len(t.code) for t in tasks if t.glow is not None) == 12
    assert all(t.code.shape[-1] % 8 == 0 and not t.code.requires_grad for t in tasks)


def test_every_weight_learns(problem, autoencoder):
    net, tasks = problem
    opt = torch.optim.SGD(net.wtm.parameters(), 0.1)
    for _ in range(3):                                      # the last layers start at zero and pass nothing back at first
        opt.zero_grad()
        weigh(batch_losses(net, autoencoder, tasks, TransferCfg(), torch.Generator().manual_seed(0)), TransferCfg()).backward()
        opt.step()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.wtm.parameters())
    assert all(p.grad is None for p in autoencoder.parameters())


@pytest.mark.parametrize("term", ["colour", "shape", "light", "pose"])
def test_every_term_of_the_loss_reaches_the_wtm(problem, autoencoder, term):
    net, tasks = problem
    batch_losses(net, autoencoder, tasks, TransferCfg(), torch.Generator().manual_seed(0))[term].backward()
    assert net.wtm.outlet[-1].weight.grad.abs().sum() > 0


def test_one_batch_can_be_learned(problem, autoencoder):
    net, tasks = problem
    cfg, opt = TransferCfg(w_keep=0), torch.optim.AdamW(net.wtm.parameters(), 3e-3)        # outlines too
    losses = []
    for _ in range(60):
        terms = batch_losses(net, autoencoder, tasks, cfg, torch.Generator().manual_seed(1))
        opt.zero_grad()
        weigh(terms, cfg).backward()
        opt.step()
        losses.append({k: v.item() for k, v in terms.items()})
    assert all(losses[-1][k] < share * losses[0][k] for k, share in (("colour", 0.5), ("shape", 0.85), ("light", 0.3)))


def test_an_outline_is_held_where_only_its_pose_is_judged(problem, autoencoder):
    """Else the network paints beside an object until the outline measures as the right pose."""
    net, tasks = problem
    start, changed = {k: v.clone() for k, v in net.state_dict().items()}, []
    for w_keep in (0.0, 0.2):
        net.load_state_dict(start)
        cfg, opt = TransferCfg(w_keep=w_keep), torch.optim.AdamW(net.wtm.parameters(), 3e-3)
        for _ in range(60):
            terms = batch_losses(net, autoencoder, tasks, cfg, torch.Generator().manual_seed(1))
            opt.zero_grad()
            weigh(terms, cfg).backward()
            opt.step()
        changed.append(terms["keep"].item())
    assert changed[1] < 0.5 * changed[0]


def test_precision():
    assert half_precision("bfloat16", torch.device("cpu")) and not half_precision("float32", torch.device("cpu"))
    assert half_precision("auto", torch.device("cpu")) in (True, False)
