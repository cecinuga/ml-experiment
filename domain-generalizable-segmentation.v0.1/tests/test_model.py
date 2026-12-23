"""The network: shapes, what the firewall removes, what the geometry heads can see, and that it can learn."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sfunet.config import ModelCfg, load_config
from sfunet.model import DSU, SFInstUNet, SkipFirewall
from sfunet.scenes import N_CLASSES, SOURCE, draw_batch
from sfunet.training import build_model, training_loss


@pytest.mark.parametrize("cfg", [ModelCfg(), ModelCfg(kind="plain"), ModelCfg(aspp=True)])
def test_output_shapes_and_ranges(cfg):
    net = build_model(cfg, N_CLASSES).eval()
    with torch.inference_mode():
        out = net(torch.rand(2, 3, 48, 80))
    assert {k: tuple(v.shape[1:]) for k, v in out.items()} == {
        "logits": (3, 48, 80), "sdm": (1, 48, 80), "heat": (1, 48, 80), "off": (2, 48, 80),
        "bottleneck": (128, 6, 10), "shallow": (16, 48, 80)}
    assert out["sdm"].abs().max() <= 1 and 0 <= out["heat"].min() and out["heat"].max() <= 1


def test_parameter_counts():
    """The sizes the README states."""
    assert [sum(p.numel() for p in build_model(ModelCfg(kind=k), N_CLASSES).parameters())
            for k in ("sf", "plain")] == [524_471, 517_367]


def test_no_attention_anywhere():
    names = {type(m).__name__ for m in build_model(ModelCfg(aspp=True), N_CLASSES).modules()}
    assert not [n for n in names if "attention" in n.lower() or "transformer" in n.lower()]


def test_a_closed_firewall_removes_style():
    """With a = 1 a channel's gain and offset, that is, its style, cannot pass."""
    wall = SkipFirewall(4, init_in=0.5, p_drop=0.0).eval()
    torch.nn.init.constant_(wall.w, 30.0)
    x = torch.randn(2, 4, 16, 16)
    torch.testing.assert_close(wall(3.0 * x + 2.0), wall(x), atol=1e-4, rtol=1e-4)
    torch.nn.init.constant_(wall.w, -30.0)                          # a = 0: everything passes
    torch.testing.assert_close(wall(x), x)


def test_dsu_changes_statistics_only():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 16, 16) * torch.rand(4, 3, 1, 1)
    dsu = DSU(p=1.0)
    y = dsu(x)
    assert not torch.allclose(x, y)
    normalised = [(z - z.mean((2, 3), keepdim=True)) / z.std((2, 3), keepdim=True) for z in (x, y)]
    torch.testing.assert_close(normalised[0].abs(), normalised[1].abs(), atol=1e-3, rtol=1e-3)
    assert dsu.eval()(x) is x


def test_geometry_heads_do_not_see_the_full_resolution_skip():
    for tap, sees_it in (("half", False), ("full", True)):
        net = SFInstUNet(N_CLASSES, geo_tap=tap).eval()
        out = net(torch.rand(1, 3, 32, 32))
        (out["heat"].sum() + out["off"].sum()).backward()
        assert (net.firewalls[0].w.grad is not None) == sees_it


@pytest.mark.parametrize("kind", ["sf", "plain"])
def test_overfits_one_batch(kind):
    """Four scenes, 60 steps, a small network: without a bug it learns them."""
    torch.manual_seed(0)
    cfg = load_config(None, [f"model.kind={kind}", "model.widths=[8,16,16,32]", "model.skip_drop=0"])
    x, sem, inst = draw_batch(SOURCE, 4, np.random.default_rng(0))
    net = build_model(cfg.model, N_CLASSES)
    opt = torch.optim.AdamW(net.parameters(), 1e-2)
    losses = []
    for _ in range(60):
        loss, _ = training_loss(net, (torch.cat([x, x]), sem, inst, False), cfg, ramp=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0]
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
