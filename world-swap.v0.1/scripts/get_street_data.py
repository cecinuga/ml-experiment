"""Download the COCO photos that show streets and pack them, with their COCO and LVIS masks, for training.

Photos: COCO 2017. Labels: COCO instances and LVIS v1, both CC BY 4.0 (the photos keep their Flickr licences,
which is why they are downloaded and never redistributed). Every photo is shrunk once to the size training
needs, so the originals never touch the disk.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from stwm_utils.coco import LABELS_URL, LVIS_URL, fetch, photo_bytes, polygons, stream_json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from worldswap.classes import OUTDOOR, STREET, STREET_NAMES  # noqa: E402
from worldswap.data import PackWriter, Photo, encode  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/get_street_data.py                            # every street photo: about 5 GB of download, 3 GB kept
  uv run scripts/get_street_data.py --train 4000 --val 400     # a first, smaller set
  uv run scripts/get_street_data.py --train 0                  # only the validation pack
"""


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


def download(photo: Photo, split: str, side: int, quality: int) -> tuple[tuple[bytes, bytes], tuple[int, int]]:
    """The photo encoded for the pack, shrunk so that its long side is at most `side` px, and its height and width."""
    image = cv2.imdecode(np.frombuffer(photo_bytes(split, photo.id), np.uint8), cv2.IMREAD_COLOR)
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

    fetch(LABELS_URL, args.raw / "annotations_trainval2017.zip")
    for split, limit in (("val", args.val), ("train", args.train)):
        if limit != 0:
            fetch(LVIS_URL.format(split=split), args.raw / f"lvis_v1_{split}.json.zip")
            pack(choose(read_labels(args.raw, split), limit, args.seed), split, args.out / split, args)


if __name__ == "__main__":
    main()
