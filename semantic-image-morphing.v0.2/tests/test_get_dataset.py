"""The dataset script on a miniature of COCO: which photo goes where, and what a second run does."""

from __future__ import annotations

import json
import zipfile

import cv2
import numpy as np
import pytest
from stwm_utils.testing import texture

import get_dataset as gd

KINDS = {1: "person", 2: "car", 3: "dog", 4: "cat", 5: "couch"}


def label(photo: int, kind: int, large: bool = True) -> dict:
    x, y, w, h = (20, 20, 70, 60) if large else (20, 20, 8, 8)
    return {"image_id": photo, "category_id": kind, "iscrowd": 0, "bbox": [x, y, w, h], "area": w * h,
            "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]}


@pytest.fixture
def labels(tmp_path):
    """80 photos: 20 with a car, 20 with a dog, 40 with a cat or a couch; every fifth shows a person too."""
    photos = [{"id": i, "width": 120, "height": 100} for i in range(1, 81)]
    things = [label(i, 2 if i <= 20 else 3 if i <= 40 else 4 + i % 2) for i in range(1, 81)]
    things += [label(i, 1, large=False) for i in range(5, 81, 5)]
    content = {"images": photos, "annotations": things, "categories": [{"id": k, "name": n} for k, n in KINDS.items()]}
    path = tmp_path / "labels.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("annotations/instances_train2017.json", json.dumps(content))
        z.writestr("annotations/instances_val2017.json", json.dumps(content))
    return path


def test_no_photo_with_a_new_kind_is_trained_on(labels):
    chosen = gd.choose(labels, train=20, val=4, test=8, seed=0)
    assert len(chosen["train"]) == 20 and len(chosen["val"]) == 4
    assert all(i > 40 for i in chosen["train"] + chosen["val"])
    assert all(i % 5 for i in chosen["val"])                                # nobody in the photos that are drawn
    assert all(i <= 40 and kind in ("car", "dog") for kind, i, _ in chosen["test/new"])
    familiar = {i for _, i, _ in chosen["test/familiar"]}
    assert familiar and not familiar & {*chosen["train"], *chosen["val"]}
    assert all(kind in ("cat", "couch") for kind, *_ in chosen["test/familiar"])
    assert [kind for kind, *_ in chosen["test/new"]] == ["car", "dog"] * 4
    assert chosen == gd.choose(labels, train=20, val=4, test=8, seed=0)


def test_objects_that_are_small_cut_or_crowds_are_not_tested():
    photo = {"width": 120, "height": 100}
    good = label(1, 2)
    assert gd.whole_object(good, photo)
    assert not gd.whole_object(label(1, 2, large=False), photo)
    assert not gd.whole_object(good | {"iscrowd": 1}, photo)
    assert not gd.whole_object(good | {"bbox": [2, 20, 70, 60]}, photo)
    assert not gd.whole_object(good | {"bbox": [20, 20, 95, 60]}, photo)


def test_a_second_run_makes_only_what_is_missing(labels, tmp_path, monkeypatch):
    asked = []

    def photo_bytes(split: str, i: int) -> bytes:
        asked.append((split, i))
        return cv2.imencode(".jpg", texture(100, 120, i))[1].tobytes()

    monkeypatch.setattr(gd, "photo_bytes", photo_bytes)
    monkeypatch.setattr(gd, "fetch", lambda url, path: labels)
    monkeypatch.setattr(gd, "LOOK", {"car": (1,), "dog": (21,)})
    out = tmp_path / "dataset"
    out.mkdir()
    choice = gd.build(out, 6, 2, 4, 0)
    assert len(asked) == 6 + 2 + 2 + 4 + 4 and ("val", 21) in asked
    train = gd.files(out, "train", choice["train"])
    assert min(cv2.imread(str(train[0])).shape[:2]) == gd.SIDE
    new = gd.files(out, "test/new", choice["test/new"])[0]
    mask = cv2.imread(str(new.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == (100, 120) and mask[50, 50] == 255 and mask[5, 5] == 0

    asked.clear()
    gd.build(out, 6, 2, 4, 0)
    assert asked == []
    train[0].unlink()
    assert "5 photos, 1 missing" in gd.describe(out)
    gd.build(out, 6, 2, 4, 0)
    assert asked == [("train", choice["train"][0])]
    with pytest.raises(SystemExit, match="another --out"):
        gd.build(out, 7, 2, 4, 0)
    gd.draw_sheet(out, tmp_path / "sheet.png", 0, columns=2, side=32)
    assert (tmp_path / "sheet.png").exists()


def test_a_photo_that_fails_is_reported(labels, tmp_path, monkeypatch):
    def broken(split: str, i: int) -> bytes:
        raise OSError("no network")

    monkeypatch.setattr(gd, "photo_bytes", broken)
    monkeypatch.setattr(gd, "fetch", lambda url, path: labels)
    monkeypatch.setattr(gd, "LOOK", {})
    (tmp_path / "d").mkdir()
    with pytest.raises(SystemExit, match="run this again"):
        gd.build(tmp_path / "d", 3, 1, 2, 0)
    assert "missing" in gd.describe(tmp_path / "d")
