"""Objects to maps and back, and the metric, on cases whose answer is known."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sfunet.instances import UNKNOWN, group_instances, instance_targets, unflip
from sfunet.metrics import panoptic_quality
from sfunet.scenes import N_CLASSES, SOURCE, draw_batch, make_layout


def perfect_output(sem: torch.Tensor, inst: torch.Tensor, n_classes: int = N_CLASSES) -> dict[str, torch.Tensor]:
    """What a network that makes no mistake would answer for these labels."""
    heat, off, sdm = instance_targets(inst.numpy())
    logits = 20.0 * torch.nn.functional.one_hot(sem, n_classes).permute(0, 3, 1, 2).float()
    return {"logits": logits, "heat": heat, "off": off, "sdm": sdm}


def two_squares() -> tuple[torch.Tensor, torch.Tensor]:
    """Two touching 10 x 10 objects of class 1 and one of class 2 on their own."""
    sem, inst = torch.zeros(2, 1, 40, 40, dtype=torch.long)
    for k, (y, x, c) in enumerate([(5, 5, 1), (5, 15, 1), (25, 20, 2)], start=1):
        sem[0, y:y + 10, x:x + 10], inst[0, y:y + 10, x:x + 10] = c, k
    return sem, inst


def test_targets_of_a_square():
    _, inst = two_squares()
    heat, off, sdm = instance_targets(inst.numpy())
    assert heat[0, 0, 9, 9] == pytest.approx(np.exp(-0.5 / 8))      # half a pixel off the centre (9.5, 9.5), sigma 2
    assert off[0, :, 5, 5].tolist() == [4.5, 4.5] and off[0, :, 0, 0].tolist() == [0, 0]
    assert sdm[0, 0, 9, 14] == sdm[0, 0, 9, 15] == -1 / 8           # the shared edge is an outline of both
    assert sdm[0, 0, 9, 9] == -5 / 8 and sdm[0, 0, 4, 9] == 1 / 8 and sdm.max() == 1


def test_perfect_maps_give_the_objects_back():
    _, sem, inst = draw_batch(SOURCE, 32, np.random.default_rng(3))
    found = group_instances(perfect_output(sem, inst))
    assert panoptic_quality(found, sem.numpy(), inst.numpy(), N_CLASSES) == pytest.approx((1.0, 1.0), abs=0.01)


def test_a_crowd_is_not_cut_short():
    sem, inst = (torch.from_numpy(a)[None] for a in make_layout(np.random.default_rng(7), size=192, crowd=12))
    out = perfect_output(sem, inst)
    n = int(inst.max())
    assert n > 30 and len(group_instances(out)[0][1]) >= 0.95 * n
    assert len(group_instances(out, top_k=10)[0][1]) == 10


def test_an_object_the_class_head_misses_is_still_cut_out():
    sem, inst = two_squares()
    out = perfect_output(sem, inst)
    out["logits"][0, :, inst[0] == 3] = torch.tensor([20.0, 0, 0])[:, None]
    found, classes = group_instances(out)[0]
    k = found[30, 25]
    assert classes[k] == UNKNOWN and ((found == k) == (inst[0] == 3).numpy()).mean() > 0.99
    assert sorted(classes.values()) == [UNKNOWN, 1, 1]
    assert sorted(group_instances(out, unknown_conf=0.0)[0][1].values())[0] > 0       # 0 = always name it


def test_the_unknown_class_is_reported_as_unknown():
    sem, inst = two_squares()
    sem[inst == 3] = N_CLASSES
    out = perfect_output(sem, inst, N_CLASSES + 1)
    assert sorted(group_instances(out, unknown_class=N_CLASSES)[0][1].values()) == [UNKNOWN, 1, 1]


def test_unflip_undoes_a_mirror():
    _, sem, inst = draw_batch(SOURCE, 4, np.random.default_rng(0))
    mirrored = unflip(perfect_output(sem.flip(-1), inst.flip(-1)))
    for k, v in perfect_output(sem, inst).items():
        torch.testing.assert_close(mirrored[k], v, atol=1e-5, rtol=0)


def test_panoptic_quality_by_hand():
    sem, inst = (a.numpy() for a in two_squares())
    found = inst[0].copy()
    found[5:15, 5:7] = 0                                            # object 1 loses 2 of its 10 columns: IoU 0.8
    found[found == 2] = 0                                           # object 2 is missed
    found[35:39, 0:4] = 4                                           # and one is invented
    aware, agnostic = panoptic_quality([(found, {1: 1, 3: 1, 4: 2})], sem, inst, N_CLASSES)
    assert agnostic == pytest.approx((0.8 + 1.0) / (2 + 0.5 + 0.5))
    # class 1: one match (0.8), object 3 wrongly named 1, object 2 missed; class 2: no match
    assert aware == pytest.approx((0.8 / (1 + 0.5 + 0.5) + 0) / 2)
