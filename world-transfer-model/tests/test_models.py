"""The two networks: what holds by construction, and that both can learn."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import wtm
from wtm.bank import make_plan
from wtm.config import Config
from wtm.field_model import FieldWTM
from wtm.layers import CropEncoder, EntityMixer
from wtm.paste import compose, keep_detail, paste, place, shadow_zone, visible_parts
from wtm.tolerance import Tolerances
from wtm.token_model import TokenWTM, fill_box
from wtm.training import make_batch, training_loss
from wtm.worlds import CROP, PURPOSES, SIZE, depth_scale, draw_marks

MODELS = [TokenWTM, FieldWTM]


def run(net, t, **changes):
    seen = replace(t.seen, **changes)
    return net(t.image, seen, make_plan(seen, t.bank, t.row, Tolerances()), t.bank)


@pytest.fixture(params=MODELS, ids=["token", "field"])
def net(request):
    torch.manual_seed(0)
    return request.param()


def test_output_is_a_picture(net, transfers):
    picture, cover = run(net, transfers)
    assert picture.shape == transfers.image.shape and cover.shape == (16, 1, SIZE, SIZE)
    assert picture.min() >= 0 and cover.min() >= 0 and cover.max() <= 1 + 1e-6


def test_no_attention(net):
    names = [type(m).__name__.lower() for m in net.modules()]
    assert not any("attention" in n or "transformer" in n for n in names)
    assert not any(isinstance(m, nn.Softmax) for m in net.modules())
    for path in Path(wtm.__file__).parent.glob("*.py"):                     # nor written by hand
        assert not re.search(r"softmax|MultiheadAttention|scaled_dot_product", path.read_text()), path.name


def test_similarity_ranks_the_matches_and_never_weighs_them(net, transfers):
    """Attention would answer to every change of a similarity. Here only the order of the entities counts."""
    nn.init.normal_(net.mixer.merge[-1].weight, std=0.1)
    seen, bank = transfers.seen, transfers.bank
    plan = make_plan(seen, bank, transfers.row, Tolerances())
    sharper = make_plan(replace(seen, meaning=7 * seen.meaning), bank, transfers.row, Tolerances())
    for name in ("index", "bottom", "log_size", "log_aspect", "light"):
        assert torch.equal(getattr(plan, name), getattr(sharper, name))
    picked = bank.log_size[transfers.row[:, None, None], plan.index]
    free = make_plan(seen, bank, transfers.row, Tolerances(size=float("inf")))
    assert torch.allclose(free.log_size, picked.mean(-1) + depth_scale(seen.anchor[..., 1]).log())


def test_any_number_of_matches_and_their_order(net, transfers):
    """After the best match, the order does not matter, and k is a run-time choice."""
    for k in (1, 6):
        plan = make_plan(transfers.seen, transfers.bank, transfers.row, Tolerances(), k)
        net(transfers.image, transfers.seen, plan, transfers.bank)
    nn.init.normal_(net.mixer.merge[-1].weight, std=0.1)                    # an untrained mixer ignores the others
    shuffled = torch.tensor([0, 4, 2, 5, 1, 3])
    a = net(transfers.image, transfers.seen, plan, transfers.bank)[0]
    b = net(transfers.image, transfers.seen, replace(plan, index=plan.index[..., shuffled]), transfers.bank)[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_token_model_cannot_see_the_input_picture(transfers):
    net = TokenWTM()
    plan = make_plan(transfers.seen, transfers.bank, transfers.row, Tolerances())
    a, b = (net(x, transfers.seen, plan, transfers.bank)[0] for x in (transfers.image, 1 - transfers.image))
    assert torch.equal(a, b)


def test_an_object_without_an_analogue_is_kept(net, transfers):
    """The purpose tolerance: with the lights gone from every bank, lights keep their own pixels, the rest changes."""
    light = PURPOSES.index("light")
    bank = transfers.bank
    left = torch.ones(bank.meaning.shape[1], dtype=torch.bool)
    left[light * 3:(light + 1) * 3] = False                                 # the fixture has 3 entities per purpose
    bank = replace(bank, **{f: getattr(bank, f)[:, left]
                            for f in ("crop", "meaning", "log_size", "log_aspect", "lift")})
    seen, scenes = transfers.seen, transfers.scenes
    plan = make_plan(seen, bank, transfers.row, Tolerances(size=float("inf"), purpose=0.5))
    orphan = scenes.purpose == light
    assert torch.equal(plan.keep, orphan) and (orphan & scenes.present).any()
    assert torch.equal(plan.log_size[orphan], seen.log_size[orphan])
    out = net(transfers.image, seen, plan, bank)[0]
    kept = (transfers.visible * (orphan & scenes.present)[:, :, None, None]).sum(1) > 0.999
    other = (transfers.visible * (~orphan & scenes.present)[:, :, None, None]).sum(1) > 0.999
    change = (out - transfers.image).abs().mean(1)
    assert change[kept].max() < 1e-3 and change[other].mean() > 0.05


def test_field_model_can_return_its_input(transfers):
    """With a gain of 1 and nothing to paint, the output is the input. (Training does not lead there.)"""
    net = FieldWTM()
    nn.init.zeros_(net.unet.last.weight)
    net.unet.last.bias.data = torch.tensor([0.0] * 7 + [-30.0])             # the last channel says where to paint
    out = run(net, transfers)[0]
    assert torch.allclose(out, transfers.image, atol=1e-6)
    assert run(FieldWTM(keep_input=False), transfers)[0].shape == out.shape


def test_detail_is_kept_where_nothing_changed(transfers):
    """A repainted, spotless picture gets the input's spots back, and is untouched where objects and shadows are."""
    t = transfers
    plan = make_plan(t.seen, t.bank, t.row, Tolerances())
    spotless = torch.full_like(t.image, 0.5)
    cover = torch.zeros_like(t.image[:, :1])
    out = keep_detail(spotless, cover, t.image, t.seen, plan)
    zone = shadow_zone(t.seen, plan.sides[..., 0]) | (t.visible.sum(1, keepdim=True) > 0.05)
    assert torch.equal(out[zone.expand_as(out)], spotless[zone.expand_as(out)])
    marks = draw_marks(t.scenes)
    around = F.max_pool2d((marks < 0.8).float(), 5, 1, 2) > 0
    free = F.max_pool2d(zone.float(), 9, 1, 4) == 0
    spot, bare = free & (marks < 0.8), free & around & (marks > 0.999)
    grey = out.mean(1, keepdim=True)
    assert spot.sum() > 20 and grey[spot].mean() < 0.85 * grey[bare].mean()
    everywhere = keep_detail(spotless, torch.ones_like(cover), t.image, t.seen, plan)
    assert torch.equal(everywhere, spotless)                                # new objects are never touched


def test_untrained_mixer_copies_the_best_match():
    codes = torch.randn(2, 4, 3, 56)
    out = EntityMixer()(codes, torch.randn(2, 4, 3, 16), torch.randn(2, 4, 3), torch.randn(2, 4, 16))
    assert torch.equal(out, codes[:, :, 0])


def test_a_drawing_is_stretched_to_fill_its_box():
    cover = torch.zeros(1, CROP, CROP)
    cover[0, 8:24, 4:20] = 1                                                # half the box, off its middle
    bottom, sides = torch.tensor([[30.0, 50.0]]), torch.tensor([[20.0, 12.0]])
    where = fill_box(cover, bottom, sides)
    drawn = place(cover[:, None], *where)[0, 0] > 0.5
    rows, columns = (torch.arange(SIZE)[drawn.any(d)] for d in (1, 0))
    assert columns.min() == 20 and columns.max() == 39 and rows.min() == 38 and rows.max() == 49
    full = fill_box(torch.ones(1, CROP, CROP), bottom, sides)
    assert torch.allclose(full[0], bottom, atol=1e-5) and torch.allclose(full[1], sides)


def test_shape_code_ignores_colour():
    crop = torch.rand(3, 4, CROP, CROP)
    encoder = CropEncoder()
    tinted = crop.clone()
    tinted[:, :3] = 0.3 + 0.5 * crop[:, :3]                                 # the same contrast change everywhere
    a, b = encoder(crop), encoder(tinted)
    assert torch.allclose(a[:, :32], b[:, :32], atol=1e-3) and not torch.allclose(a[:, 32:], b[:, 32:], atol=1e-3)


def test_place_fills_its_box():
    layer = place(torch.ones(1, 1, 8, 8), torch.tensor([[32.0, 40.0]]), torch.tensor([[10.0, 20.0]]))[0, 0]
    assert abs(layer.sum().item() - 200) < 8
    assert layer[21:39, 28:36].min() > 0.99 and layer[:18].max() == 0 and layer[42:].max() == 0


def test_painting_order():
    near, far = torch.tensor([1.0, 1.0]), torch.tensor([0.2, 1.0])
    layers = torch.stack([far, near])[None, :, :, None, None]
    picture, cover = compose(torch.zeros(1, 1, 1, 1), layers)
    assert picture.item() == 1 and cover.item() == 1
    assert visible_parts(layers[:, :, 1])[0, :, 0, 0].tolist() == [0, 1]


def test_paste_keeps_what_it_should(transfers):
    plan = make_plan(transfers.seen, transfers.bank, transfers.row, Tolerances())
    empty = replace(transfers.seen, present=torch.zeros_like(transfers.seen.present))
    picture, visible = paste(transfers.image, empty, plan, transfers.bank)
    assert visible.max() == 0 and picture.shape == transfers.image.shape


@pytest.mark.parametrize("kind", ["token", "field"])
@pytest.mark.parametrize("whole_world", [False, True])
def test_every_weight_learns(worlds, kind, whole_world):
    cfg = Config()
    cfg.data.batch_worlds, cfg.data.scenes_per_world = 2, 2
    torch.manual_seed(0)
    net = {"token": TokenWTM, "field": FieldWTM}[kind](whole_world)
    for p in net.parameters():                                              # zero layers would block the gradient
        if p.abs().sum() == 0:
            nn.init.normal_(p, std=0.01)
    batch = make_batch(worlds, cfg.data, torch.Generator().manual_seed(0), kind == "field")
    training_loss(net, batch, cfg.train)[0].backward()
    assert not [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]


@pytest.mark.parametrize("kind", ["token", "field"])
def test_one_batch_can_be_learned(worlds, kind):
    cfg = Config()
    cfg.data.batch_worlds, cfg.data.scenes_per_world = 2, 1
    torch.manual_seed(0)
    net = {"token": TokenWTM, "field": FieldWTM}[kind]()
    batch = make_batch(worlds, cfg.data, torch.Generator().manual_seed(0), kind == "field")
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    first = None
    for _ in range(90):                                                     # the field model starts from its input
        loss, terms = training_loss(net, batch, cfg.train)
        first = first or terms["picture"].item()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), cfg.train.grad_clip)     # as in training
        opt.step()
    assert terms["picture"].item() < 0.4 * first


def test_the_readme_gives_the_real_numbers():
    """The tables of the README: the weights of every part, and every setting it names, as in the code."""
    nets, parts, settings, config = (TokenWTM(), FieldWTM()), set(), set(), Config()
    for line in (Path(__file__).parents[1] / "README.md").read_text("utf-8").splitlines():
        cells = [c.strip(" *") for c in line.strip("|").split("|")]
        name = cells[0].strip("`")
        if not line.startswith("| `") and cells[0] not in ("all", "learned weights"):
            continue
        section, _, key = name.partition(".")
        if hasattr(config, section):
            assert float(cells[1].replace(",", "")) == getattr(getattr(config, section), key), name
            settings.add(name)
        else:
            for net, said in zip(nets, cells[-2:]):
                part = net if name in ("all", "learned weights") else dict(net.named_modules()).get(name)
                assert (f"{sum(p.numel() for p in part.parameters()):,}" if part else "") == said, name
            parts.add(section)
    assert parts >= {n for net in nets for n, _ in net.named_children()} and len(settings) >= 10
