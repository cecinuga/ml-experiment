"""The segmenter against facts known from outside: weight counts, shapes, and what must not change its output."""

from __future__ import annotations

from collections import OrderedDict

import pytest
import torch

from worldswap.checkpoint import load_segmenter, load_weights, read_published
from worldswap.classes import COCO, STREET_NAMES, published_rows
from worldswap.evaluate import inference_copy
from worldswap.model import BINS, Segmenter, count_parameters, load_published, published_order


def test_weight_count_is_the_published_one():
    """3,409,968 for 80 classes, of which BINS are the constants 0..15 that we keep as a buffer."""
    assert count_parameters(Segmenter(80)) + BINS == 3_409_968


def test_no_attention_anywhere():
    kinds = {type(m).__name__ for m in Segmenter(3).modules()}
    assert not any("ttention" in k or "Transformer" in k or k in ("Softmax", "Linear") for k in kinds)


@pytest.mark.parametrize("height, width", [(64, 96), (160, 160)])
def test_output_shapes(height, width):
    model = Segmenter(5, width=.125).eval()
    raw = model(torch.rand(2, 3, height, width))
    cells = sum((height // s) * (width // s) for s in (8, 16, 32))
    assert raw.scores.shape == (2, cells, 5) and raw.boxes.shape == (2, cells, 4 * BINS)
    assert raw.protos.shape == (2, 32, height // 4, width // 4)
    boxes = model.decode_boxes(raw) * raw.strides[:, None]
    assert (boxes[..., 2:] >= boxes[..., :2]).all()
    assert raw.centres[0].tolist() == [.5, .5] and raw.strides.unique().tolist() == [8, 16, 32]


def test_fusing_batch_norm_does_not_change_the_output():
    torch.manual_seed(0)
    model = Segmenter(4, width=.125)
    model(torch.rand(2, 3, 64, 64))                                 # give the running statistics some values
    model.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        before, after = model(x), inference_copy(model)(x)
    assert torch.allclose(before.scores, after.scores, atol=1e-4)
    assert torch.allclose(before.protos, after.protos, atol=1e-4)
    assert count_parameters(model) > count_parameters(inference_copy(model))


def fake_published(model: Segmenter) -> "OrderedDict[str, torch.Tensor]":
    """The state dict of a published checkpoint would look like this: other names, the same order, one extra tensor."""
    state = model.state_dict()
    out = OrderedDict((f"model.{i}.weight", state[name].clone()) for i, name in enumerate(published_order(model)))
    out["model.22.dfl.conv.weight"] = torch.arange(BINS).float()
    return out


def test_published_weights_give_the_same_boxes_and_known_classes():
    torch.manual_seed(0)
    source, target = Segmenter(80).eval(), Segmenter(len(STREET_NAMES), class_width=80).eval()
    assert load_published(target, fake_published(source), published_rows()) == []
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        theirs, ours = source(x), target(x)
    assert torch.equal(theirs.boxes, ours.boxes) and torch.equal(theirs.protos, ours.protos)
    for i, name in enumerate(STREET_NAMES):
        if name in COCO:
            assert torch.allclose(ours.scores[..., i], theirs.scores[..., COCO.index(name)], atol=1e-5)
        else:
            for stride in (8, 16, 32):                              # unknown classes: one low score per scale, whatever the photo
                level = ours.scores[0, ours.strides == stride, i]
                assert level.max() - level.min() < 1e-5 and level.max() < -5


def test_published_weights_of_another_size_are_reported():
    assert load_published(Segmenter(30, width=.125, class_width=80), fake_published(Segmenter(80)), {})


def test_reading_a_checkpoint_never_runs_its_code(tmp_path):
    """A pickled object that would create a file when loaded must stay a husk."""
    class Trap:
        def __reduce__(self):
            return open, (str(tmp_path / "sprung"), "w")

    torch.save({"model": Trap(), "ema": None}, tmp_path / "trap.pt")
    assert not read_published(tmp_path / "trap.pt")
    assert not (tmp_path / "sprung").exists()


def test_own_checkpoint_round_trip(tmp_path):
    model = Segmenter(3, width=.125).eval()
    torch.save(dict(weights=model.state_dict(), args=model.args, names=["a", "b", "c"], step=7), tmp_path / "best.pt")
    again, names = load_segmenter(tmp_path / "best.pt")
    fresh = Segmenter(3, width=.125).eval()
    assert "step 7" in load_weights(fresh, tmp_path / "best.pt", names)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert names == ("a", "b", "c") and torch.equal(model(x).scores, again(x).scores) and torch.equal(model(x).scores, fresh(x).scores)
