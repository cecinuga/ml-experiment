"""Download the COCO photos that show streets and pack them, with their COCO and LVIS masks, for training.

Photos: COCO 2017. Labels: COCO instances and LVIS v1, both CC BY 4.0 (the photos keep their Flickr licences,
which is why they are downloaded and never redistributed). Every photo is shrunk once to the size training
needs, so the originals never touch the disk.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from worldswap.classes import OUTDOOR, STREET, STREET_NAMES  # noqa: E402
from worldswap.data import PackWriter, Photo, encode  # noqa: E402

COCO_ZIP = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
LVIS_ZIP = "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_{split}.json.zip"
PHOTO_URL = "https://s3.amazonaws.com/images.cocodataset.org/{split}2017/{id:012d}.jpg"
EXAMPLES = """examples:
  uv run scripts/get_street_data.py                            # every street photo: about 5 GB of download, 3 GB kept
  uv run scripts/get_street_data.py --train 4000 --val 400     # a first, smaller set
  uv run scripts/get_street_data.py --train 0                  # only the validation pack
"""


def fetch(url: str, path: Path) -> Path:
    """Download `url` to `path` unless it is there. A partial file never gets the final name."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        part = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(path)
    return path


def stream_json(archive: Path, member: str, keys: tuple[str, ...], chunk: int = 1 << 22) -> Iterator[tuple[str, dict]]:
    """(key, item) for every item of the top-level lists named in `keys`, one at a time.

    The label files are single JSON objects of up to 1.1 GB, and loading the training ones whole takes 9 GB of
    memory. Here only the item being read exists, whatever the size of the file.
    """
    decoder, space = json.JSONDecoder(), re.compile(r"\s*")
    with zipfile.ZipFile(archive) as z, io.TextIOWrapper(z.open(member), "utf-8") as text:
        buffer, at = "", 0

        def more() -> None:
            nonlocal buffer, at
            new = text.read(chunk)
            if not new:
                raise ValueError(f"{archive}: {member} ends too early; delete the archive and download it again")
            buffer, at = buffer[at:] + new, 0

        def peek() -> str:
            nonlocal at
            while (at := space.match(buffer, at).end()) == len(buffer):
                more()
            return buffer[at]

        def value() -> object:
            nonlocal at
            peek()
            while True:
                try:
                    found, end = decoder.raw_decode(buffer, at)
                    if end < len(buffer):               # at the very end a number may still go on
                        at = end
                        return found
                except json.JSONDecodeError:            # cut in the middle of an item
                    pass
                more()

        peek()
        at += 1                                         # the opening brace
        while (mark := peek()) != "}":
            if mark == ",":
                at += 1
                continue
            key = value()
            peek()
            at += 1                                     # the colon
            if peek() != "[":
                value()
                continue
            at += 1
            while (mark := peek()) != "]":
                if mark == ",":
                    at += 1
                    continue
                item = value()
                if key in keys:
                    yield key, item
            at += 1


def polygons(segmentation) -> list[np.ndarray]:
    """COCO polygons as (n, 2) float32 arrays; [] for the run-length masks COCO uses for crowds."""
    if not isinstance(segmentation, list):
        return []
    return [np.asarray(p, np.float32).reshape(-1, 2) for p in segmentation if len(p) >= 6]


def read_labels(raw: Path, split: str) -> dict[int, Photo]:
    """Every photo that both COCO `split`2017 and LVIS `split` contain, with the labels of the STREET classes.

    `checked[c]` says whether a photo is a valid negative for class c: always for COCO classes; for LVIS
    classes only where LVIS searched the whole photo for it. When a class joins several LVIS categories, one
    category that was searched is enough (a photo without streetlights hardly hides a lamppost).
    """
    files = {"coco": (raw / "annotations_trainval2017.zip", f"annotations/instances_{split}2017.json"),
             "lvis": (raw / f"lvis_v1_{split}.json.zip", f"lvis_v1_{split}.json")}
    # the lists come in any order in the files: a first pass for the names and photos, a second for the objects
    index: dict[str, dict[int, int]] = {}               # source -> {its category id: our class}
    images: dict[str, list[dict]] = {}
    for source, file in files.items():
        index[source], images[source] = {}, []
        ours = {label: k for k, c in enumerate(STREET) if c.source == source for label in c.labels}
        for key, item in stream_json(*file, ("categories", "images")):
            if key == "images":
                images[source].append({k: v for k, v in item.items() if not k.endswith("url")})
            elif item["name"] in ours:
                index[source][item["id"]] = ours[item["name"]]

    size = {i["id"]: (i["height"], i["width"]) for i in images["coco"]}
    known = index["lvis"]
    photos = {}
    for image in images["lvis"]:
        if image["id"] in size:
            photo = Photo(image["id"], size[image["id"]], checked=np.array([c.source == "coco" for c in STREET]))
            photo.checked[[known[c] for c in image["neg_category_ids"] if c in known]] = True
            photos[image["id"]] = photo
    for source, file in files.items():
        for _, a in stream_json(*file, ("annotations",)):
            photo, k = photos.get(a["image_id"]), index[source].get(a["category_id"])
            if photo is None or k is None:
                continue
            x, y, w, h = a["bbox"]
            if a.get("iscrowd") or not (rings := polygons(a["segmentation"])):
                photo.ignore.append((k, x, y, x + w, y + h))
            else:
                photo.objects.append((k, rings))
                photo.checked[k] = True
    for image in images["lvis"]:                # positives LVIS did not label one by one: not a valid negative
        if image["id"] in photos:
            photos[image["id"]].checked[[known[c] for c in image["not_exhaustive_category_ids"] if c in known]] = False
    return photos


def choose(photos: dict[int, Photo], limit: int, seed: int) -> list[Photo]:
    """Photos of streets, at most `limit` (negative: all), those with LVIS street objects first, then shuffled."""
    lvis = {k for k, c in enumerate(STREET) if c.source == "lvis"}
    outdoor = {STREET_NAMES.index(n) for n in OUTDOOR}
    rank = np.random.default_rng(seed).permutation(len(photos))
    picked = []
    for r, photo in zip(rank, photos.values()):
        seen = {k for k, _ in photo.objects}
        if seen & (lvis | outdoor):
            picked.append((not seen & lvis, r, photo))
    picked = [p for *_, p in sorted(picked, key=lambda t: t[:2])]
    return picked if limit < 0 else picked[:limit]


def download(photo: Photo, split: str, side: int, quality: int, tries: int = 4) -> tuple[tuple[bytes, bytes], tuple[int, int]]:
    """The photo encoded for the pack, shrunk so that its long side is at most `side` px, and its height and width."""
    url = PHOTO_URL.format(split=split, id=photo.id)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            break
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    scale = side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return encode(image, quality), image.shape[:2]


def pack(photos: list[Photo], split: str, out: Path, args) -> None:
    """Download with many threads, write with one, in order: memory holds a few hundred small JPEGs at most."""
    started, step = time.time(), 256
    with PackWriter(out, STREET_NAMES) as writer, ThreadPoolExecutor(args.threads) as pool:
        for i in range(0, len(photos), step):
            chunk = photos[i:i + step]
            for photo, stored in zip(chunk, pool.map(lambda p: download(p, split, args.side, args.quality), chunk)):
                writer.add(photo, *stored)
            print(f"{split}: {i + len(chunk)}/{len(photos)} photos, {writer.bytes / 1e6:.0f} MB, "
                  f"{time.time() - started:.0f} s", flush=True)
    counts = defaultdict(int)
    for photo in photos:
        for k, _ in photo.objects:
            counts[k] += 1
    print(", ".join(f"{STREET_NAMES[k]} {n}" for k, n in sorted(counts.items(), key=lambda t: -t[1])))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("what to pack")
    g.add_argument("--train", type=int, default=-1, metavar="N", help="training photos; -1 = every street photo (default: -1)")
    g.add_argument("--val", type=int, default=1000, metavar="N", help="validation photos, from COCO val2017 (default: 1000)")
    g.add_argument("--side", type=int, default=640, help="long side of the stored photos, px (default: 640)")
    g.add_argument("--quality", type=int, default=85, help="JPEG quality of the stored photos (default: 85)")
    g.add_argument("--seed", type=int, default=0, help="which photos a limit keeps (default: 0)")
    g = p.add_argument_group("where")
    g.add_argument("--out", type=Path, default=Path("../datasets/street"), help="packs go here (default: ../datasets/street)")
    g.add_argument("--raw", type=Path, default=Path("../datasets/street/raw"),
                   help="label archives, about 0.7 GB, are kept here (default: ../datasets/street/raw)")
    g.add_argument("--threads", type=int, default=32, help="parallel downloads (default: 32)")
    args = p.parse_args()

    fetch(COCO_ZIP, args.raw / "annotations_trainval2017.zip")
    for split, limit in (("val", args.val), ("train", args.train)):
        if limit != 0:
            fetch(LVIS_ZIP.format(split=split), args.raw / f"lvis_v1_{split}.json.zip")
            pack(choose(read_labels(args.raw, split), limit, args.seed), split, args.out / split, args)


if __name__ == "__main__":
    main()
