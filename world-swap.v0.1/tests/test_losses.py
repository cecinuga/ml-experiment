"""The losses against hand-computed values, and the promises made in the docstrings of `losses.py`."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from worldswap.data import Augment, SizeSchedule, TrainBatches
from worldswap.losses import LossWeights, assign, class_weights, complete_iou, mask_loss, segmentation_loss, side_distribution_loss
from worldswap.model import BINS, Segmenter


@pytest.fixture()
def batch(toy_pack):
    return TrainBatches(toy_pack, 4, SizeSchedule([160], [1.], 10), Augment(), seed=0, rare=0., plain_from=5)[0]


@pytest.fixture()
def model(toy_pack):
    torch.manual_seed(0)
    return Segmenter(len(toy_pack.names), width=.125, class_width=16)


def run(model, batch):
    return model(batch.images.float() / 255)


def test_complete_iou_known_values():
    a = torch.tensor([[0., 0, 10, 10]])
    assert complete_iou(a, a).item() == pytest.approx(1, abs=1e-5)
    # shifted by half: IoU 1/3, centres 5 apart, enclosing box 15 x 10, same shape
    assert complete_iou(a, a + torch.tensor([5., 0, 5, 0])).item() == pytest.approx(1 / 3 - 25 / 325, abs=1e-5)
    assert complete_iou(a, a + 100).item() < 0


def test_side_distribution_loss_is_lowest_between_the_right_bins():
    target = torch.full((1, 4), 3.3)
    best = torch.full((1, 4, BINS), -30.)
    best[..., 3], best[..., 4] = math.log(.7), math.log(.3)
    entropy = -(.7 * math.log(.7) + .3 * math.log(.3))
    assert side_distribution_loss(best.flatten(1), target).item() == pytest.approx(entropy, abs=1e-4)
    assert side_distribution_loss(torch.zeros(1, 4 * BINS), target).item() == pytest.approx(math.log(BINS), abs=1e-4)


def test_every_object_keeps_an_answer(model, batch):
    """At the start predicted boxes overlap nothing. Objects must not be dropped for that (they were, see LEAST_OVERLAP)."""
    raw = run(model, batch)
    centres = raw.centres * raw.strides[:, None]
    far_away = torch.zeros(*raw.boxes.shape[:2], 4) + torch.tensor([-50., -50, -49, -49])
    a = assign(raw.scores.detach(), far_away, centres, batch)
    assert a.valid.any(1).float().mean() > .9
    assert ((a.quality >= 0) & (a.quality <= 1)).all() and (a.quality[a.valid] > 0).all()
    taken = (batch.photo[:, None] * len(centres) + a.cell)[a.valid]
    assert len(taken.unique()) == len(taken)                            # one cell never answers for two objects


def test_a_perfect_answer_is_chosen(model, batch):
    raw = run(model, batch)
    centres = raw.centres * raw.strides[:, None]
    boxes, scores = torch.zeros(*raw.boxes.shape[:2], 4), torch.full_like(raw.scores, -9.)
    inside = ((centres[None] > batch.boxes[:, None, :2]) & (centres[None] < batch.boxes[:, None, 2:])).all(-1)
    k = int(inside.sum(1).argmax())                                     # an object with room for many cells
    cell = int(inside[k].nonzero()[3])
    boxes[batch.photo[k], cell], scores[batch.photo[k], cell, batch.labels[k]] = batch.boxes[k], 5.
    a = assign(scores, boxes, centres, batch)
    assert a.cell[k][a.valid[k]][0] == cell and a.quality[k, 0] == pytest.approx(1, abs=1e-4)


def test_sampled_mask_loss_is_unbiased(model, batch):
    """Few random points estimate the mean over the whole box: averaged over draws, both must agree."""
    torch.manual_seed(1)
    big = ((batch.boxes[:, 2:] - batch.boxes[:, :2]).min(1).values > 16).nonzero()[:, 0]
    raw = run(model, batch)
    coefs, protos = torch.randn(len(batch.boxes), 2, 32), raw.protos.detach()
    whole = mask_loss(coefs, protos, batch, points=0)[big]
    draws = torch.stack([mask_loss(coefs, protos, batch, points=64)[big] for _ in range(200)])
    error = (draws.mean(0) - whole).abs()
    assert len(big) >= 3 and (error <= 5 * draws.std(0) / 200 ** .5 + .03 * whole).all()


def test_unsearched_classes_cost_nothing(model, batch):
    """Predicting a class nobody looked for must not change the loss; for a searched one it must."""
    raw = run(model, batch)
    absent = next(c for c in range(raw.scores.shape[-1]) if c not in batch.labels)
    batch.checked[:, :, absent] = False
    loud = copy.copy(raw)
    loud.scores = raw.scores.clone()
    loud.scores[..., absent] = 8.
    loss = lambda r: segmentation_loss(model, r, batch, LossWeights(points=0))[0].item()
    assert loss(loud) == loss(raw)
    batch.checked[:, :, absent] = True
    assert loss(loud) > 2 * loss(raw)


def test_checked_lists_follow_the_quadrants(batch):
    centres = torch.tensor([[2., 2], [150, 2], [2, 150], [150, 150]])
    batch.checked[0] = False
    for q in range(4):
        batch.checked[0, q, q] = True
    batch.ignore = torch.tensor([[1., 5, 0, 0, 10, 10]])
    w = class_weights(batch, centres, batch.checked.shape[-1])
    assert torch.equal(w[0, :, :4], torch.eye(4, dtype=torch.bool))
    assert not w[1, 0, 5] and w[1, 1, 5]                                # a crowd excuses its own region only


def test_a_batch_without_objects_still_teaches(model, batch):
    empty = copy.copy(batch)
    for field in ("boxes", "labels", "photo", "slot"):
        setattr(empty, field, getattr(batch, field)[:0])
    empty.maps = torch.zeros_like(batch.maps)
    loss, parts = segmentation_loss(model, run(model, empty), empty, LossWeights())
    loss.backward()
    assert parts["cls"] > 0 and parts["box"] == parts["mask"] == 0 and torch.isfinite(loss)


def test_sampled_and_whole_masks_train_the_same_way(model, batch):
    """The gradient of the sampled loss points where that of the whole one does."""
    grads = []
    for points in (0, 128):
        torch.manual_seed(0)
        model.zero_grad()
        segmentation_loss(model, run(model, batch), batch, LossWeights(points=points))[0].backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    assert torch.cosine_similarity(*grads, dim=0) > .95 and np.isfinite(grads[1].norm().item())
