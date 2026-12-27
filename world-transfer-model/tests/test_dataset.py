"""The photo dataset: which world a photo is of, how two sets of labels become one map, and an honest split.

Then what a second run does: it finds out what is there and goes on from it. Everything runs on tiny label files
written here. Nothing is downloaded."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import get_dataset as gd  # noqa: E402

H, W = 60, 80
WORLDS = """
[city]
words = ["street"]
ground = ["road"]
share = 0.3

[snow]
words = ["snow"]
ground = ["snow"]
share = 0.3
unseen = true
"""
CATEGORIES = [{"id": 1, "name": "car", "isthing": 1}, {"id": 2, "name": "road", "isthing": 0},
              {"id": 3, "name": "snow", "isthing": 0}, {"id": 4, "name": "sky-other-merged", "isthing": 0}]


def box(x: int, y: int, w: int, h: int) -> list[float]:
    """An outline as COCO writes it. Its last row and column are drawn, so it covers (w + 1) x (h + 1) pixels."""
    return [x, y, x + w, y, x + w, y + h, x, y + h]


def scene_ids() -> np.ndarray:
    """Sky (id 40) over ground (id 20), with two cars (ids 11 and 70000) on it."""
    ids = np.full((H, W), 40, np.int32)
    ids[20:] = 20
    ids[30:45, 5:25] = 11
    ids[30:45, 40:60] = 70000                               # needs the third byte of the PNG
    return ids


def photo(captions: list[str], ground: str = "road", share: float = 0.6, cars: tuple[float, ...] = (0.1, 0.1)):
    pixels = H * W
    return gd.Photo(1, "val", H, W, captions=captions, segments=[
        {"id": 1, "name": ground, "kind": "region", "area": share * pixels},
        *({"id": 2 + i, "name": "car", "kind": "object", "area": a * pixels} for i, a in enumerate(cars))])


@pytest.fixture
def worlds(tmp_path):
    (tmp_path / "worlds.toml").write_text(WORLDS)
    return gd.load_worlds(tmp_path / "worlds.toml")


def test_the_shipped_worlds_load():
    worlds = {w.name: w for w in gd.load_worlds(ROOT / "configs" / "worlds.toml")}
    assert worlds["city"].named_in(["A STREET.", "two streets", "streetlight", "a downtown"]) == 3
    assert {w.name for w in worlds.values() if w.unseen} == {"harbour", "snow"}
    assert worlds["forest"].captions == 1 and worlds["city"].captions == 3


def test_labels_become_plain_names():
    for label, name in {"building-other-merged": "building", "wall-brick": "brick wall", "door-stuff": "door",
                        "sky-other-merged": "sky", "window-blind": "window blind", "sea": "sea"}.items():
        assert gd.plain_name(label, region=True) == name
    for label, name in {"horse_buggy": "horse buggy", "traffic light": "traffic light", "bus_(vehicle)": "bus",
                        "flip-flop_(sandal)": "flip-flop"}.items():
        assert gd.plain_name(label) == name


def test_a_world_needs_its_captions_and_its_ground(worlds):
    street, plain = "cars on a street", "two cars"
    assert gd.world_of(photo([street] * 3 + [plain] * 2), worlds).name == "city"
    assert gd.world_of(photo([street] * 2 + [plain] * 3), worlds) is None                     # too few captions
    assert gd.world_of(photo([street] * 5, share=0.2), worlds) is None                        # too little road


def test_a_photo_of_two_worlds_is_of_neither(worlds):
    both = photo(["a street"] * 3 + ["a street in the snow"] * 2)
    assert gd.world_of(both, worlds).name == "city"                                           # nothing white in it
    both.segments.append({"id": 9, "name": "snow", "kind": "region", "area": 0.3 * H * W})
    assert gd.world_of(both, worlds) is None


def test_a_scene_has_several_objects_and_no_giant():
    assert gd.is_scene(photo([]), 2) and not gd.is_scene(photo([], cars=(0.1,)), 2)
    assert not gd.is_scene(photo([], cars=(0.1, 0.6)), 2)


def test_two_sets_of_labels_become_one_map():
    ids = scene_ids()
    segments = [{"id": i, "name": n, "kind": k, "area": int((ids == i).sum())} for i, n, k in (
        (11, "car", "object"), (20, "road", "region"), (40, "sky", "region"), (70000, "car", "object"))]
    finer = [("wheel", [np.reshape(box(8, 38, 6, 6), (-1, 2))]),                              # inside the first car
             ("car", [np.reshape(box(40, 30, 19, 14), (-1, 2))]),                             # the second car again
             ("lantern", [np.reshape(box(71, 7, 2, 2), (-1, 2))]),                            # inside the street lamp
             ("street lamp", [np.reshape(box(70, 5, 4, 30), (-1, 2))])]                       # over sky and road
    labels, entities = gd.merge_labels(ids, segments, finer, (W, H))
    assert [(e["name"], e["from"]) for e in entities] == [
        ("road", "coco"), ("sky", "coco"), ("car", "coco"), ("car", "coco"), ("street lamp", "lvis")]
    assert [e["id"] for e in entities] == [1, 2, 3, 4, 5] and labels.dtype == np.uint8
    lamp = entities[-1]
    assert lamp["box"] == [70, 5, 5, 31] and lamp["pixels"] == 5 * 31 == (labels == 5).sum()
    assert sum(e["pixels"] for e in entities) == H * W                      # every pixel belongs to one entity


def test_what_is_too_small_is_left_out():
    ids = scene_ids()
    ids[50:54, 70:74] = 5                                                   # 16 pixels
    segments = [{"id": i, "name": n, "kind": "object", "area": int((ids == i).sum())}
                for i, n in ((5, "cup"), (11, "car"), (20, "road"), (40, "sky"), (70000, "car"))]
    labels, entities = gd.merge_labels(ids, segments, [], (W, H))
    assert "cup" not in [e["name"] for e in entities] and (labels[50:54, 70:74] == 0).all()
    assert set(np.unique(labels)) == {0} | {e["id"] for e in entities}


def test_the_split_shares_no_photo_and_hides_the_unseen_worlds(worlds):
    photos = [gd.Photo(1000 * s + 10 * i + w, split, world=name) for s, split in enumerate(("val", "train"))
              for i in range(20) for w, name in enumerate(("city", "snow"))]
    small = gd.divide(photos, worlds, {"train": 5, "val": 4, "test": -1}, seed=0)
    large = gd.divide(photos, worlds, {"train": -1, "val": 4, "test": -1}, seed=0)
    assert {k: len(v) for k, v in small.items()} == {"train": 5, "val": 4, "test": 40}
    assert {k: len(v) for k, v in large.items()} == {"train": 16, "val": 4, "test": 40}
    ids = [p.id for v in large.values() for p in v]
    assert len(ids) == len(set(ids))
    assert {p.world for k in ("train", "val") for p in large[k]} == {"city"}
    assert {p.split for p in large["test"]} == {"val"} and {p.split for p in large["train"] + large["val"]} == {"train"}
    assert [p.id for p in small["val"]] == [p.id for p in large["val"]]     # more training photos, the same val


def test_black_and_white_photos_are_recognised():
    grey = np.repeat(np.random.default_rng(0).integers(0, 256, (H, W, 1), np.uint8), 3, 2)
    assert not gd.has_colour(grey)
    grey[20:30, 20:40] = (40, 40, 200)                                      # one red object in the snow
    assert gd.has_colour(grey)


def write_zip(path: Path, members: dict) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for name, content in members.items():
            z.writestr(name, content if isinstance(content, bytes) else json.dumps(content))


def fake_coco(raw: Path) -> None:
    """The four archives with 6 street photos in each split of COCO, and 2 of snow. Photo 3 of each is grey."""
    ids = scene_ids()
    png = cv2.imencode(".png", np.stack([ids >> 16, ids >> 8 & 255, ids & 255], -1).astype(np.uint8))[1].tobytes()
    captions, panoptic, lvis, masks = {}, {}, {}, {}
    for split, first in (("val", 100), ("train", 200)):
        photos = {first + i: "snow" if i >= 6 else "street" for i in range(8)}
        captions[f"annotations/captions_{split}2017.json"] = {
            "licenses": [{"id": 1, "url": "http://licence"}],
            "images": [{"id": i, "height": H, "width": W, "license": 1, "flickr_url": f"http://{i}"} for i in photos],
            "annotations": [{"image_id": i, "caption": f"cars in the {w}"} for i, w in photos.items()] * 5}
        panoptic[f"annotations/panoptic_{split}2017.json"] = {"annotations": [
            {"image_id": i, "segments_info": [
                {"id": s, "category_id": c, "iscrowd": 0, "area": int((ids == s).sum())}
                for s, c in ((11, 1), (70000, 1), (20, 2 if w == "street" else 3), (40, 4))]}
            for i, w in photos.items()],
            "categories": CATEGORIES}
        lvis[split] = {"annotations": [{"image_id": i, "category_id": 7, "segmentation": [box(64, 5, 10, 30)]}
                                       for i in photos], "categories": [{"id": 7, "name": "streetlight"}]}
        masks[split] = {f"panoptic_{split}2017/{i:012d}.png": png for i in photos}
        write_zip(raw / f"lvis_v1_{split}.json.zip", {f"lvis_v1_{split}.json": lvis[split]})
        write_zip(raw / f"panoptic_{split}2017.zip", masks[split])
    write_zip(raw / "annotations_trainval2017.zip", captions)
    write_zip(raw / "panoptic_annotations_trainval2017.zip", panoptic)


def fake_photo(split: str, photo_id: int) -> bytes:
    image = np.full((H, W, 3), 128, np.uint8)
    if photo_id % 100 != 3:
        image[:, :40] = (200, 60, 20)
    return cv2.imencode(".jpg", image)[1].tobytes()


@pytest.fixture
def script(tmp_path, monkeypatch):
    """The whole script on small archives: call it with options. `asked` are the photos it downloaded."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "worlds.toml").write_text(WORLDS)
    fake_coco(tmp_path / "raw")

    class Script:
        out, raw, worlds, asked, stop_at = tmp_path / "dataset", tmp_path / "raw", tmp_path / "worlds.toml", [], None

        def __call__(self, *options, out=None):
            self.asked.clear()
            monkeypatch.setattr(sys, "argv", [
                "get_dataset.py", "--worlds", str(self.worlds), "--raw", str(self.raw), "--out", str(out or self.out),
                "--side", "40", "--threads", "1", *options])
            gd.main()

        def photo(self, split, photo_id):
            if len(self.asked) == self.stop_at:
                raise KeyboardInterrupt
            self.asked.append(photo_id)
            return fake_photo(split, photo_id)

        def files(self, out=None):
            """What a user of the dataset finds: the pictures and the lists."""
            out = out or self.out
            return {p.relative_to(out).as_posix(): p.read_bytes() for f in gd.FOLDERS for p in (out / f).rglob("*.*")}

    script = Script()
    monkeypatch.setattr(gd, "photo_bytes", script.photo)
    return script


def test_from_the_archives_to_the_folders(script, tmp_path, capsys):
    script("--val", "1", "--train", "-1")
    scenes = {f: gd.read_scenes(script.out / f) for f in ("train", "val", "test")}
    names = [s["image"] for f in scenes.values() for s in f]
    assert len(names) == len(set(names)) == 5 + 7                           # 6 + 8 photos, less the 2 grey ones
    assert {s["world"] for s in scenes["train"] + scenes["val"]} == {"city"}
    assert sorted(s["world"] for s in scenes["test"]) == ["city"] * 5 + ["snow"] * 2
    for folder, lines in scenes.items():
        for s in lines:
            image = cv2.imread(str(script.out / folder / s["image"]))
            mask = cv2.imread(str(script.out / folder / s["mask"]), -1)
            assert image.shape == (30, 40, 3) == (s["height"], s["width"], 3) and mask.shape == (30, 40)
            ground = "road" if s["world"] == "city" else "snow"
            assert [e["name"] for e in s["entities"]] == [ground, "sky", "car", "car", "streetlight"]
            assert [e["pixels"] for e in s["entities"]] == [int((mask == e["id"]).sum()) for e in s["entities"]]
            assert len(s["captions"]) == 5 and s["licence"] == "http://licence"
    pictures = {f"{f}/{s[k]}" for f, lines in scenes.items() for s in lines for k in ("image", "mask")}
    assert set(script.files()) == pictures | {f"{f}/scenes.jsonl" for f in scenes}
    assert "city" in capsys.readouterr().out
    script("--sheet", str(tmp_path / "sheet.png"))
    assert cv2.imread(str(tmp_path / "sheet.png")).shape[0] == 2 * 224      # a row for each world


@pytest.mark.parametrize("stop_at", [0, 1, 6, 13])
def test_a_stopped_run_goes_on(script, tmp_path, capsys, stop_at):
    """Stopped while it downloads photos: no photo is downloaded twice, and the end is the same, byte for byte."""
    script("--val", "1", out=tmp_path / "at-once")
    every = list(script.asked)
    script.stop_at = stop_at
    with pytest.raises(SystemExit, match="Run the same command again"):
        script("--val", "1")
    assert script.asked == every[:stop_at] and not list(script.out.rglob("scenes.jsonl"))
    script.stop_at = None
    capsys.readouterr()
    script()                                                                # without --val: as in the last run
    assert script.asked == every[stop_at:]
    assert script.files() == script.files(tmp_path / "at-once")
    assert f"downloaded {14 - stop_at} of {14 - stop_at} photos" in capsys.readouterr().out


def test_stopped_while_it_draws_the_maps(script, tmp_path, monkeypatch):
    script(out=tmp_path / "at-once")
    draw, drawn = gd.draw_map, []

    def stop(photo, *rest):
        if len(drawn) == 7:
            raise KeyboardInterrupt
        drawn.append(photo.id)
        return draw(photo, *rest)

    monkeypatch.setattr(gd, "draw_map", stop)
    with pytest.raises(SystemExit, match="Run the same command again"):
        script()
    monkeypatch.setattr(gd, "draw_map", draw)
    script()
    assert script.asked == [] and script.files() == script.files(tmp_path / "at-once")


def test_a_complete_dataset_needs_neither_the_network_nor_the_labels(script, capsys):
    script()
    before = script.files()
    for archive in script.raw.iterdir():
        archive.unlink()
    capsys.readouterr()
    script()
    said = capsys.readouterr().out
    assert script.asked == [] and script.files() == before
    assert "nothing to download" in said and "0 of 4 archives" in said and said.count("photos, complete") == 3
    lost = next((script.out / "test").glob("*/*.jpg"))
    lost.write_bytes(lost.read_bytes()[:-50])                               # half a photo is no photo
    script("--check")
    assert "7 photos, 1 to download" in capsys.readouterr().out and script.asked == [] and script.files() != before
    script()
    assert script.asked == [int(lost.stem)] and script.files() == before


def test_a_lost_map_is_drawn_again(script, capsys):
    script()
    before = script.files()
    for broken in (lambda p: p.unlink(), lambda p: p.write_bytes(p.read_bytes()[:20]), lambda p: p.write_bytes(b"")):
        broken(next((script.out / "test").glob("*/*.png")))
        script("--check")
        assert "maps to draw" in capsys.readouterr().out
        script()
        assert script.asked == [] and script.files() == before


def test_other_options_download_only_what_is_new(script, tmp_path, capsys):
    script("--train", "2", "--val", "1")
    small, asked = script.files(), list(script.asked)
    script("--train", "-1")
    assert len(script.asked) == 3 and not set(script.asked) & set(asked)    # 6 city photos in all, 3 were there
    script("--train", "-1", "--val", "1", out=tmp_path / "at-once")
    assert script.files() == script.files(tmp_path / "at-once")
    script("--val", "3")                                                    # photos change folders
    assert script.asked == []
    script("--train", "2", "--val", "1")                                    # less: the others wait in spare/
    assert script.asked == [] and script.files() == small
    assert "They wait in" in capsys.readouterr().out and list((script.out / "spare").glob("city/*.jpg"))
    script("--train", "-1")
    assert script.asked == [] and script.files() == script.files(tmp_path / "at-once")
    script.worlds.write_text(WORLDS.replace("[city]", "[town]"))            # the same photos under another world
    script()
    assert script.asked == [] and {s["world"] for s in gd.read_scenes(script.out / "train")} == {"town"}


def test_photos_of_another_size_are_not_mixed(script):
    script()
    before = script.files()
    with pytest.raises(SystemExit, match="long side of 40 pixels"):
        script("--side", "20")
    (script.out / "chosen.json").unlink()                                   # a folder of an older version of the script
    with pytest.raises(SystemExit, match="Choose another --out"):
        script("--side", "20")
    assert {k: v for k, v in before.items() if k.endswith("jpg")}.items() <= script.files().items()
    script()
    assert script.files() == before
