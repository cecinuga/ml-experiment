"""Build the photos from COCO 2017: photos of anything for training, objects with their outlines for testing.

Thirteen kinds of things are kept out of the training: a photo that shows one of them anywhere never gets into train/
or val/. They are what the test is about. No label is stored with the training photos, the labels only sort them.

    train/           12,000 photos, short side 256. Nothing is known about them
    val/             32 photos like those, without people, to watch a training run
    look/            the photos of the figures in the README, with an outline of one object each
    test/new/        104 objects of the thirteen kinds, with outlines
    test/familiar/   104 objects of other kinds, from photos that are not in train/

Every run first looks at what is on the disk and then does only what is missing, so it can be stopped anywhere and
started again. The names of the chosen photos are in chosen.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from stwm_utils.coco import LABELS_URL, fetch, photo_bytes, polygons, stream_json
from stwm_utils.data import read_image, write_image
from stwm_utils.scripting import grid_image

ROOT = Path(__file__).resolve().parents[1]
NEW_KINDS = ("car", "dog", "zebra", "giraffe", "bus", "elephant", "bear", "teddy bear", "airplane", "vase", "orange",
             "cow", "motorcycle")
PEOPLE = "person"           # never an object of the test: nobody asked them, and the task is to change how things look
SIDE = 256                  # pixels, short side of the stored training photos
QUALITY = 92                # of their JPEGs
AREA = 0.12, 0.6            # share of its photo that a test object covers
RIM = 8                     # pixels between a test object and the border of its photo: a cut object has no shape
CROWDED = 5                 # largest number of labelled things in the photo of a test object
LOOK = {"car": (97679,), "dog": (347930,), "zebra": (317024,), "bus": (122606,), "cow": (118594,), "bear": (519611,),
        "giraffe": (359781,), "teddy bear": (409268,), "elephant": (514979,), "couch": (81061,)}    # of COCO's val2017
PARTS = ("train", "val", "look", "test/new", "test/familiar")
EXAMPLES = """examples:
  uv run scripts/get_dataset.py                                # downloads 2.3 GB, keeps 690 MB, about 5 minutes
  uv run scripts/get_dataset.py                                # again: checks it, and makes only what is missing
  uv run scripts/get_dataset.py --train 2000                   # fewer photos to train on
  uv run scripts/get_dataset.py --check                        # only say what is there
  uv run scripts/get_dataset.py --sheet outputs/dataset.jpg    # look at it: random photos of each folder"""


def whole_object(a: dict, photo: dict) -> bool:
    """Is this labelled thing large enough and entirely in its photo?"""
    x, y, w, h = a["bbox"]
    share = a["area"] / (photo["width"] * photo["height"])
    return (not a["iscrowd"] and AREA[0] < share < AREA[1] and min(x, y) > RIM and x + w < photo["width"] - RIM
            and y + h < photo["height"] - RIM)


def draw_lots(by_kind: dict[str, list], count: int, rng: np.random.Generator) -> list:
    """`count` items, one of each kind in turn, so that a kind with many photos does not fill the test."""
    piles = [[pile[i] for i in rng.permutation(len(pile))] for _, pile in sorted(by_kind.items())]
    turns = [pile[i] for i in range(max(map(len, piles), default=0)) for pile in piles if i < len(pile)]
    return turns[:count]


def choose(labels: Path, train: int, val: int, test: int, seed: int) -> dict[str, list]:
    """Which photos go where: {"train": [photo id], "val": [photo id], "test/new": [[kind, photo id, polygons]], ...}"""
    photos, things, kinds = {}, defaultdict(list), {}
    for key, item in stream_json(labels, "annotations/instances_train2017.json", ("images", "annotations", "categories")):
        if key == "images":
            photos[item["id"]] = item
        elif key == "categories":
            kinds[item["id"]] = item["name"]
        else:                               # outlines are most of the file, and only few are ever drawn
            large = whole_object(item, photos[item["image_id"]])
            things[item["image_id"]].append((item["category_id"], item["segmentation"] if large else None))
    shown = {i: {kinds[kind] for kind, _ in things[i]} for i in photos}
    rng = np.random.default_rng(seed)
    order = rng.permutation([i for i in photos if not shown[i] & set(NEW_KINDS)]).tolist()
    chosen = {"train": order[:train]}
    rest = [i for i in order[train:] if PEOPLE not in shown[i]]
    chosen["val"], rest = rest[:val], set(rest[val:])
    objects = {"test/new": defaultdict(list), "test/familiar": defaultdict(list)}
    for i, found in things.items():
        for kind, outline in found:
            if outline and len(found) <= CROWDED:
                if kinds[kind] in NEW_KINDS:
                    objects["test/new"][kinds[kind]].append([kinds[kind], i, outline])
                elif i in rest:
                    objects["test/familiar"][kinds[kind]].append([kinds[kind], i, outline])
    for part, by_kind in objects.items():
        one_each = {kind: list({i: [k, i, o] for k, i, o in pile}.values()) for kind, pile in by_kind.items()}
        chosen[part] = draw_lots(one_each, test, rng)
    return chosen


def choose_look(labels: Path) -> list:
    """The objects of the figures, in the form of a test part: the largest thing of its kind in each photo."""
    kinds, found = {}, defaultdict(list)
    wanted = {i for ids in LOOK.values() for i in ids}
    for key, item in stream_json(labels, "annotations/instances_val2017.json", ("annotations", "categories")):
        if key == "categories":
            kinds[item["id"]] = item["name"]
        elif item["image_id"] in wanted and not item["iscrowd"]:
            found[item["image_id"]].append(item)
    return [[kind, i, max((a for a in found[i] if kinds[a["category_id"]] == kind), key=lambda a: a["area"])["segmentation"]]
            for kind, ids in LOOK.items() for i in ids]


def files(out: Path, part: str, chosen: list) -> list[Path]:
    """Where the photos of a part are stored, in the order of `chosen`."""
    if part in ("train", "val"):
        return [out / part / f"{i}.jpg" for i in chosen]
    return [out / part / f"{kind.replace(' ', '-')}_{i}.jpg" for kind, i, _ in chosen]


def store(path: Path, data: bytes) -> None:
    """A run that is killed must not leave half a file."""
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.replace(path)


def make(path: Path, part: str, item: int | list) -> str:
    """Download one photo. Returns what went wrong, "" if nothing did."""
    try:
        if part in ("train", "val"):
            photo = cv2.imdecode(np.frombuffer(photo_bytes("train", item), np.uint8), cv2.IMREAD_COLOR)
            scale = SIDE / min(photo.shape[:2])
            photo = cv2.resize(photo, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            store(path, cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes())
            return ""
        _, i, outline = item
        data = photo_bytes("val" if part == "look" else "train", i)
        photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        mask = np.zeros(photo.shape[:2], np.uint8)
        for polygon in polygons(outline):
            cv2.fillPoly(mask, [polygon.round().astype(np.int32)], 255)
        store(path.with_suffix(".png"), cv2.imencode(".png", mask)[1].tobytes())
        store(path, data)                   # last: a photo on the disk means that its outline is there too
        return ""
    except (OSError, cv2.error) as e:
        return f"{path.name}: {e}"


def build(out: Path, train: int, val: int, test: int, seed: int) -> dict:
    """Make what is missing. Returns the content of chosen.json."""
    settings = {"train": train, "val": val, "test": test, "seed": seed}
    record = out / "chosen.json"
    choice = json.loads(record.read_text("utf-8")) if record.exists() else None
    if choice is None:
        labels = fetch(LABELS_URL, out / "raw" / "annotations_trainval2017.zip")
        print("choosing the photos, about a minute", flush=True)
        choice = {"settings": settings, **choose(labels, train, val, test, seed), "look": choose_look(labels)}
        record.write_text(json.dumps(choice), "utf-8")
    elif choice["settings"] != settings:
        raise SystemExit(f"{out} was made with {choice['settings']}. Use those settings, or another --out")
    failed = []
    for part in PARTS:
        (out / part).mkdir(parents=True, exist_ok=True)
        todo = [(path, part, item) for path, item in zip(files(out, part, choice[part]), choice[part])
                if not path.exists()]
        if todo:
            print(f"{part}: {len(todo)} photos to download", flush=True)
            with ThreadPoolExecutor(32) as pool:
                failed += [e for e in pool.map(lambda job: make(*job), todo) if e]
    if failed:
        raise SystemExit(f"{len(failed)} photos are missing, run this again. The first: {failed[0]}")
    return choice


def describe(out: Path) -> str:
    """What is on the disk, in words."""
    record = out / "chosen.json"
    if not record.exists():
        return f"{out} is empty: run this script without --check"
    choice, rows = json.loads(record.read_text("utf-8")), [f"{out} holds:"]
    for part in PARTS:
        there = sum(path.exists() for path in files(out, part, choice[part]))
        rows.append(f"  {part:14} {there:6,} photos" + ("" if there == len(choice[part]) else
                                                        f", {len(choice[part]) - there:,} missing"))
    return "\n".join(rows)


def draw_sheet(out: Path, path: Path, seed: int, columns: int = 12, side: int = 128) -> None:
    """Two random rows of each folder. An outline is drawn in green."""
    rng, rows = np.random.default_rng(seed), []
    for part in PARTS:
        photos = sorted((out / part).glob("*.jpg"))
        chosen = [photos[i] for i in rng.permutation(len(photos))[:2 * columns]]
        tiles = [np.full((side, side, 3), 255, np.uint8) for _ in range(2 * columns)]
        for tile, file in zip(tiles, chosen):
            photo = read_image(file)
            if file.with_suffix(".png").exists():
                mask = cv2.imread(str(file.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
                lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(photo, lines, -1, (0, 255, 0), 4)
            scale = side / max(photo.shape[:2])
            photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:side, :side]
            tile[:photo.shape[0], :photo.shape[1]] = photo
        rows += [tiles[:columns], tiles[columns:]]
    write_image(path, grid_image(rows))
    print(f"wrote {path}")


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("the dataset")
    g.add_argument("--out", type=Path, default=ROOT / "dataset", help="folder to fill. Default: dataset/ of this project")
    g.add_argument("--train", type=int, default=12_000, help="photos to train on. Default: %(default)s")
    g.add_argument("--val", type=int, default=32, help="photos to watch the training with. Default: %(default)s")
    g.add_argument("--test", type=int, default=104, help="objects in each of the two test folders. Default: %(default)s")
    g.add_argument("--seed", type=int, default=0, help="which photos are chosen. Default: %(default)s")
    g = p.add_argument_group("look only")
    g.add_argument("--check", action="store_true", help="say what is on the disk and stop. Default: off")
    g.add_argument("--sheet", type=Path, metavar="FILE", help="draw random photos of every folder. Default: none")
    return p.parse_args()


def main() -> None:
    a = parse()
    if not a.check:
        build(a.out, a.train, a.val, a.test, a.seed)
    print(describe(a.out))
    if a.sheet:
        draw_sheet(a.out, a.sheet, a.seed)


if __name__ == "__main__":
    main()
