"""Average precision and detection with answers known by hand."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldswap.evaluate import busy_photos, contact_sheet, score, summary
from worldswap.metrics import MaskAP, average_precision, match
from worldswap.model import Segmenter
from worldswap.postprocess import Detections, crop_masks, detect, suppress, to_instances

NOBODY = np.zeros((0, 10, 10), bool)


def square(x0: int, width: int = 4) -> np.ndarray:
    m = np.zeros((10, 10), bool)
    m[:4, x0:x0 + width] = True
    return m


def collect(masks, labels, scores, true_masks, true_labels, checked=(True, True), excused=None):
    ap = MaskAP(2)
    ap.add(np.array(masks).reshape(-1, 10, 10).astype(bool), np.array(labels, int), np.array(scores), np.array(true_masks).reshape(-1, 10, 10).astype(bool),
           np.array(true_labels, int), np.array(checked), np.zeros(len(labels), bool) if excused is None else np.array(excused))
    return ap


def test_average_precision_by_hand():
    assert average_precision(np.array([1, 1]), 2) == 1
    assert average_precision(np.array([1, 0, 1]), 2) == pytest.approx((51 + 50 * 2 / 3) / 101)      # recall 0-0.5, then 0.5-1
    assert average_precision(np.array([0, 0]), 2) == 0 and average_precision(np.array([]), 2) == 0


def test_an_object_is_found_only_once():
    iou = np.array([[.9, 0.], [.8, 0.], [.0, .6]])
    hit = match(iou)
    assert hit[0].tolist() == [True, False, True] and hit[-1].tolist() == [False, False, False]


def test_a_shifted_mask_counts_up_to_its_overlap():
    ap, ap50 = collect([square(1)], [0], [.9], [square(0)], [0]).result()          # IoU 12 / 20 = 0.6: right at 0.50, 0.55 and 0.60
    assert ap50[0] == 1 and ap[0] == pytest.approx(.3) and np.isnan(ap[1])


def test_unsearched_classes_and_crowds_are_no_mistakes():
    wrong_first = dict(masks=[square(5), square(0)], labels=[0, 0], scores=[.9, .8], true_masks=[square(0)], true_labels=[0])
    assert collect(**wrong_first).result()[1][0] == pytest.approx(.5)
    assert collect(**wrong_first, checked=(False, True)).result()[1][0] == 1
    assert collect(**wrong_first, excused=[True, False]).result()[1][0] == 1


def test_missed_objects_give_zero_not_nothing():
    assert collect(NOBODY, [], [], [square(0)], [1]).result()[1][1] == 0


def test_the_start_score_balances_missed_and_made_up():
    """Right at 0.9 and 0.3, wrong at 0.2 and 0.15: believing from 0.3 on finds everything and invents nothing."""
    found = collect([square(0), square(5), square(1), square(6)], [0] * 4, [.9, .3, .2, .15], [square(0), square(5)], [0, 0])
    assert found.start_scores().tolist() == [.3, .4]                    # and the default for a class nobody saw
    # finding one more thing does not pay for two made up, though F1 would take it
    unsure = collect([square(0), square(3), square(4), square(6)], [0] * 4, [.35, .3, .25, .2], [square(0), square(6)], [0, 0])
    assert unsure.start_scores()[0] == .35
    assert collect([square(0)], [0], [.03], [square(0)], [0]).start_scores()[0] == .15


def test_suppression_keeps_one_box_per_thing():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [30, 0, 40, 10]], np.float32)
    assert suppress(boxes, .5, 10) == [0, 2] and suppress(boxes, .9, 10) == [0, 1, 2] and suppress(boxes, .9, 1) == [0]


def test_masks_go_back_to_frame_pixels():
    """A mask over prototype cells 2-5 of a frame shrunk by one half covers frame pixels 16-48."""
    logits = np.full((1, 16, 16), -5, np.float32)
    logits[0, 2:6, 2:6] = 5
    d = Detections(np.array([[8, 8, 24, 24]], np.float32), np.array([0]), np.array([.9], np.float32), logits)
    assert crop_masks(d)[0].sum() == 16
    [found] = to_instances(d, ("car",), .5, (100, 100))
    assert found.name == "car" and found.box == (16, 16, 48, 48) and found.mask.shape == (32, 32) and found.mask.mean() > .95
    tiny = Detections(d.boxes / 10, d.labels, d.scores, logits)
    assert to_instances(tiny, ("car",), .5, (100, 100)) == []


def test_detect_respects_the_least_score_and_the_limit():
    torch.manual_seed(0)
    model = Segmenter(3, width=.125).eval()
    with torch.no_grad():
        raw = model(torch.rand(2, 3, 64, 64))
    raw.scores = torch.randn_like(raw.scores)
    for d in detect(model, raw, confidence=.6, limit=5):
        assert len(d.boxes) <= 5 and (d.scores > .6).all() and (np.diff(d.scores) <= 0).all()
    assert all(len(d.boxes) == 0 for d in detect(model, raw, confidence=.9999))


def test_scoring_a_model_leaves_it_alone(toy_pack):
    model = Segmenter(len(toy_pack.names), width=.125, class_width=16).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    scores = summary(score(model, toy_pack, 96, 4, .01, torch.device("cpu"), None), toy_pack.names)
    assert model.training and all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert 0 <= scores["ap"] <= scores["ap50"] <= 1 and "ap50/car" in scores and "ap50/bus" not in scores


def test_preview_helpers(toy_pack):
    photos = busy_photos(toy_pack, 4)
    assert len(photos) == len(set(photos.tolist())) == 4
    assert contact_sheet([np.zeros((50, 80, 3), np.uint8)] * 5, 100).shape == (150, 400, 3)
