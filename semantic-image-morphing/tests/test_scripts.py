"""The scripts, from their arguments to the files they write: the dataset, a morph, the scores."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from dataclasses import asdict

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

import evaluate
import get_dataset as gd
import morph as morph_script
from morphing.config import load_config
from morphing.data import Photos
from morphing.evaluate import Look
from morphing.training import build_model

# ---------------------------------------------------------------------------- the dataset


def jpeg(width: int, height: int, value: int) -> bytes:
    return cv2.imencode(".jpg", np.full((height, width, 3), value, np.uint8))[1].tobytes()


def scene(width: int, height: int, seed: int) -> bytes:
    """A picture unlike that of any other seed."""
    coarse = np.random.default_rng(seed).integers(0, 256, (16, 24, 3), np.uint8)
    return cv2.imencode(".jpg", cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC))[1].tobytes()


def write_archive(path, files: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def archives(tmp_path, monkeypatch):
    """Two small archives with the names and the layout of the real ones, already "downloaded". 9 cars for training and
    4 for testing, one of them tiny; 8 dogs, a cat, and a dog without a box."""
    cars = {f"stanford-cars/cars_train/{i:05d}.jpg": scene(120, 80, i) for i in range(9)}
    cars |= {f"stanford-cars/cars_test/{i:05d}.jpg": scene(120, 80, i) for i in range(100, 104)}
    cars["stanford-cars/cars_train/00000.jpg"] = jpeg(90, 40, 0)
    box = "<annotation><object><bndbox><xmin>{}</xmin><ymin>10</ymin><xmax>{}</xmax><ymax>70</ymax></bndbox></object></annotation>"
    pets = {f"oxford-iiit-pet/images/{name}.jpg": scene(200, 100, 200 + i) for i, name in
            enumerate([f"pug_{i}" for i in range(8)] + ["Bengal_1", "pug_99"])}
    pets |= {f"oxford-iiit-pet/annotations/xmls/{name}.xml": box.format(20, 100).encode() for name in
             [f"pug_{i}" for i in range(8)] + ["Bengal_1"]}
    write_archive(tmp_path / "raw" / gd.ARCHIVES["car"], cars)
    write_archive(tmp_path / "raw" / gd.ARCHIVES["dog"], pets)
    monkeypatch.setattr(gd, "HELD_OUT", 2)
    return tmp_path


def names(root, split, domain) -> set[str]:
    return {p.stem for p in (root / split / domain).glob("*.jpg")}


def test_dataset_is_split_without_overlap(archives):
    gd.build(archives, 32, 0)
    cars = {s: names(archives, s, "car") for s in ("train", "val", "test")}
    dogs = {s: names(archives, s, "dog") for s in ("train", "val", "test")}
    assert all(int(n) >= 100 for n in cars["test"]) and len(cars["test"]) == 2          # Stanford's own test photos
    assert cars["train"] | cars["val"] == {f"{i:05d}" for i in range(1, 9)}              # the tiny one is left out
    assert dogs["train"] | dogs["val"] | dogs["test"] == {f"pug_{i}" for i in range(8)}  # no cat, no dog without a box
    assert sum(map(len, dogs.values())) == 8 and len(dogs["val"]) == len(dogs["test"]) == 2
    assert Photos(archives / "train", 32)[0][0].shape == (3, 32, 32)


def test_copies_of_held_out_photos_are_found(tmp_path):
    """A photo saved again smaller and darker, or mirrored, is the same photo. Another one is not."""
    image = cv2.imdecode(np.frombuffer(scene(128, 128, 0), np.uint8), cv2.IMREAD_COLOR)
    pictures = {"test/a": image, "train/same": cv2.resize(image, (80, 80)) // 2, "train/mirrored": image[:, ::-1],
                "val/other": cv2.imdecode(np.frombuffer(scene(128, 128, 1), np.uint8), cv2.IMREAD_COLOR),
                "train/another": cv2.imdecode(np.frombuffer(scene(128, 128, 2), np.uint8), cv2.IMREAD_COLOR)}
    files = {"train": [], "val": [], "test": []}
    for name, picture in pictures.items():
        path = tmp_path / f"{name}.jpg"
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), picture)
        files[path.parent.name].append(path)
    assert {p.stem for p in gd.find_copies(files)} == {"same", "mirrored"}


def test_second_run_makes_only_what_is_missing(archives, monkeypatch):
    gd.build(archives, 32, 0)
    before = {p: p.stat().st_mtime_ns for p in archives.glob("*/*/*.jpg")}
    lost = sorted(before)[0]
    lost.unlink()
    gd.build(archives, 32, 0)
    after = {p: p.stat().st_mtime_ns for p in archives.glob("*/*/*.jpg")}
    assert set(after) == set(before) and all(after[p] == before[p] for p in before if p != lost)

    monkeypatch.setattr(gd, "fetch", lambda *_: pytest.fail("a complete dataset must not download anything"))
    gd.build(archives, 32, 0)
    assert gd.describe(archives, json.loads((archives / "chosen.json").read_text())).count("complete") == 2
    with pytest.raises(SystemExit, match="--side 32"):
        gd.build(archives, 64, 0)


# ---------------------------------------------------------------------------- morphs and scores


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    cfg = load_config(None, ["data.image_size=32", "model.latent_dim=6", "model.width=4"])
    path = tmp_path / "tiny-seed0.pt"
    torch.save({"config": asdict(cfg), "epoch": 1, "val": {}, "state": build_model(cfg).state_dict()}, path)
    return path


def run(module, monkeypatch, *args) -> None:
    monkeypatch.setattr(sys, "argv", ["script", *map(str, args)])
    module.main()


def test_morph_writes_a_strip_and_an_animation(checkpoint, drawn, tmp_path, monkeypatch):
    out = tmp_path / "out" / "strip.png"
    run(morph_script, monkeypatch, checkpoint, "--dataset", drawn / "test", "--steps", 5, "--gif-steps", 6, "--zoom", 1,
        "--compare", "--out", out)
    height, width = cv2.imread(str(out)).shape[:2]
    assert (height, width) == (3 * 36 + 4, 7 * 36 + 4)                      # three ways, five frames and two photos
    with Image.open(out.with_suffix(".gif")) as gif:
        assert gif.n_frames == 10 and gif.size == (32, 32)


def test_morph_of_your_own_photos(checkpoint, tmp_path, monkeypatch):
    for name, value in (("a", 40), ("b", 200)):
        (tmp_path / f"{name}.jpg").write_bytes(jpeg(90, 50, value))
    out = tmp_path / "own.png"
    run(morph_script, monkeypatch, checkpoint, "--a", tmp_path / "a.jpg", "--b", tmp_path / "b.jpg", "--gif-steps", 0,
        "--zoom", 1, "--out", out)
    strip = cv2.imread(str(out))
    assert strip.shape[1] == 12 * 36 + 4 and not out.with_suffix(".gif").exists()
    assert abs(int(strip[20, 20, 0]) - 40) < 3 and abs(int(strip[20, -20, 0]) - 200) < 3


def test_scores_reach_the_table_and_the_file(checkpoint, drawn, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "Look", lambda: Look(pretrained=False))
    other = checkpoint.with_name("tiny-seed1.pt")
    other.write_bytes(checkpoint.read_bytes())
    run(evaluate, monkeypatch, checkpoint, other, "--dataset", drawn, "--pairs", 8, "--out", tmp_path / "scores.json")
    printed = capsys.readouterr().out
    assert "middle: slerp" in printed and "| tiny |" in printed and "~0" in printed         # one line for both seeds
    seeds, _ = json.loads((tmp_path / "scores.json").read_text()).values()
    assert "| PCA, 6 numbers for 32 pixels |" in printed
    assert len(seeds) == 2 and seeds[0]["middle: cross-fade"]["novelty"] < 1e-6
    run(evaluate, monkeypatch, checkpoint, "--dataset", drawn, "--sheet", tmp_path / "sheet.png")
    assert cv2.imread(str(tmp_path / "sheet.png")).shape == (8 * 68 + 4, 10 * 68 + 4, 3)
