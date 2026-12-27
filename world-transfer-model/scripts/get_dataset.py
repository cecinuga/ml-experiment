"""Build the photo dataset of the world transfer models: photos sorted by world, with every object cut out and named.

A world is a kind of place whose entities belong together. No public dataset is sorted that way, so COCO 2017 is: the
captions say which world a photo shows and the labelled pixels confirm it (`configs/worlds.toml`). Entities come from
two sets of labels on the same photos. COCO's panoptic masks name every pixel (cars, people, but also sand and trees),
LVIS adds what COCO has no name for, such as street lamps and carriages.

Three rules keep the split honest. Test photos come from COCO's validation split, so a network that started from
COCO's training photos has not seen them. No photo is in two folders. And some worlds are only in the test folder.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tomllib
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from stwm_utils.coco import (LABELS_URL, LVIS_URL, PANOPTIC_URL, fetch, photo_bytes, polygons,
                             stream_json)

ROOT = Path(__file__).resolve().parents[1]
DOUBT = 2               # captions that name a second world, for a photo to be of neither
MAX_SHARE = 0.5         # of the photo that one object may cover: beyond it is a portrait, not a scene
FREE = 0.7              # share of an LVIS object outside all other objects; below it is a part of one (a wheel, a hat)
MIN_PIXELS = 64         # of an entity in the stored mask: a smaller one has no shape left
GREY = 8                # of 255: the channels of a black and white photo differ by less, but for 1% of its pixels
QUALITY = 90            # of the stored JPEGs
RESPELLED = {"window-blind": "window blind", "playingfield": "playing field"}      # no rule of plain_name fits them
EXAMPLES = """examples:
  uv run scripts/get_dataset.py                                   # 1.5 GB of labels, 1.4 GB of photos, minutes
  uv run scripts/get_dataset.py --train 100 --val 20 --test 20 --out dataset-small
  uv run scripts/get_dataset.py --train -1                        # every photo that shows one of the worlds
  uv run scripts/get_dataset.py --sheet outputs/dataset.jpg       # only draw what is already there"""


@dataclass(frozen=True)
class World:
    """One table of worlds.toml, where each field is explained."""
    name: str
    words: re.Pattern
    ground: tuple[str, ...]
    share: float
    captions: int = 3
    objects: int = 2
    unseen: bool = False

    def named_in(self, captions: list[str]) -> int:
        """How many of the captions use one of the world's words."""
        return sum(bool(self.words.search(c)) for c in captions)


@dataclass
class Photo:
    """A photo and its labels, before anything but the labels is downloaded."""
    id: int
    split: str                              # of COCO 2017: "train" or "val"
    height: int = 0
    width: int = 0
    licence: str = ""
    source: str = ""                        # its address on Flickr
    captions: list[str] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)                      # COCO's: id, name, kind, area
    finer: list[tuple[str, list[np.ndarray]]] = field(default_factory=list)   # LVIS's: name, outlines
    world: str = ""


def load_worlds(path: Path) -> list[World]:
    """The worlds of a TOML file, with their words compiled into one pattern each."""
    worlds = []
    for name, table in tomllib.loads(path.read_text("utf-8")).items():
        words = "|".join(map(re.escape, table.pop("words")))
        worlds.append(World(name, re.compile(rf"\b(?:{words})\b", re.IGNORECASE), tuple(table.pop("ground")), **table))
    return worlds


def plain_name(label: str, region: bool = False) -> str:
    """A label as a person would say it, which is also how word vectors know it.

    LVIS writes "horse_buggy" and "bus_(vehicle)". COCO's regions put the material last: "wall-brick" is a brick wall,
    "building-other-merged" a building."""
    if label in RESPELLED:
        return RESPELLED[label]
    if region:
        label = " ".join(reversed([w for w in label.split("-") if w not in ("merged", "other", "stuff")]))
    return re.sub(r"_?\(.*?\)", "", label).replace("_", " ")


def world_of(photo: Photo, worlds: list[World]) -> World | None:
    """The one world a photo shows, or None when it shows none or could be two."""
    pixels, fits = photo.height * photo.width, []
    for w in worlds:
        ground = sum(s["area"] for s in photo.segments if s["name"] in w.ground) / pixels
        named = w.named_in(photo.captions)
        if ground >= w.share and named >= min(DOUBT, w.captions):
            fits.append((w, named))
    return fits[0][0] if len(fits) == 1 and fits[0][1] >= fits[0][0].captions else None


def is_scene(photo: Photo, objects: int) -> bool:
    """At least `objects` objects, none of which fills the photo."""
    areas = [s["area"] for s in photo.segments if s["kind"] != "region"]
    return len(areas) >= objects and max(areas) <= MAX_SHARE * photo.height * photo.width


def find_photos(raw: Path, split: str, worlds: list[World]) -> list[Photo]:
    """The scenes of COCO `split`2017 that show one of the worlds, in the order of their ids."""
    photos: dict[int, Photo] = {}
    licences, meta = {}, {}
    for key, item in stream_json(raw / "annotations_trainval2017.zip", f"annotations/captions_{split}2017.json",
                                 ("licenses", "images", "annotations")):
        if key == "licenses":
            licences[item["id"]] = item["url"]
        elif key == "images":
            meta[item["id"]] = item
        else:
            photos.setdefault(item["image_id"], Photo(item["image_id"], split)).captions.append(item["caption"].strip())
    photos = {i: p for i, p in photos.items()                              # before the larger file is read
              if any(w.named_in(p.captions) >= w.captions for w in worlds)}
    names = {}
    for key, item in stream_json(raw / "panoptic_annotations_trainval2017.zip",
                                 f"annotations/panoptic_{split}2017.json", ("categories", "annotations")):
        if key == "categories":
            region = not item["isthing"]
            names[item["id"]] = (plain_name(item["name"], region), "region" if region else "object")
        elif item["image_id"] in photos:
            photos[item["image_id"]].segments = item["segments_info"]
    found = []
    for i, p in sorted(photos.items()):
        m = meta[i]
        p.height, p.width, p.licence, p.source = m["height"], m["width"], licences[m["license"]], m["flickr_url"]
        p.segments = [{"id": s["id"], "area": s["area"], "name": names[s["category_id"]][0],
                       "kind": "crowd" if s["iscrowd"] else names[s["category_id"]][1]} for s in p.segments]
        world = world_of(p, worlds)
        if world and is_scene(p, world.objects):
            p.world = world.name
            found.append(p)
    return found


def divide(photos: list[Photo], worlds: list[World], limits: dict[str, int], seed: int) -> dict[str, list[Photo]]:
    """At most limits[folder] photos of each world for "train", "val" and "test" (negative: all).

    Test photos come from COCO's validation split and the others from its training split. `val` is filled before `train`,
    so asking for more training photos does not change it."""
    unseen = {w.name for w in worlds if w.unseen}
    pools: dict[tuple[str, str], list[Photo]] = defaultdict(list)
    for p in photos:
        pools[p.split, p.world].append(p)
    rng = np.random.default_rng(seed)
    out: dict[str, list[Photo]] = {"train": [], "val": [], "test": []}
    for w in worlds:
        for split, folders in (("val", ("test",)), ("train", () if w.name in unseen else ("val", "train"))):
            pool = pools[split, w.name]
            pool = [pool[i] for i in rng.permutation(len(pool))]
            for folder in folders:
                n = len(pool) if limits[folder] < 0 else limits[folder]
                out[folder] += pool[:n]
                pool = pool[n:]
    return out


def add_lvis(photos: list[Photo], raw: Path) -> None:
    """Give the photos their LVIS objects. LVIS splits the photos its own way, so both its files are read."""
    wanted = {p.id: p for p in photos}
    for split in ("val", "train"):
        names, found = {}, []
        for key, item in stream_json(raw / f"lvis_v1_{split}.json.zip", f"lvis_v1_{split}.json",
                                     ("categories", "annotations")):
            if key == "categories":
                names[item["id"]] = plain_name(item["name"])
            elif item["image_id"] in wanted:
                found.append((item["image_id"], item["category_id"], polygons(item["segmentation"])))
        for i, category, rings in found:
            wanted[i].finer.append((names[category], rings))


def merge_labels(ids: np.ndarray, segments: list[dict], finer: list[tuple[str, list[np.ndarray]]],
                 size: tuple[int, int]) -> tuple[np.ndarray, list[dict]]:
    """One map of entities out of COCO's and LVIS's labels.

    ids: (H, W) int32, COCO's segment ids. size: (width, height) of the result. Returns a uint8 map in which 0 is
    unlabelled and n is entity n, and the entities: id, name, kind, from, box (x, y, width, height), pixels.

    COCO's segments do not overlap. An LVIS object joins if it is an object of its own: when more than 1 - FREE of it
    lies on objects that are already there, it is one of them under another name, or a part of one."""
    labels = np.zeros(ids.shape, np.uint8)
    taken = np.zeros(ids.shape, bool)                                       # by an object, not by a region
    entities = []
    for s in sorted(segments, key=lambda s: -s["area"])[:255]:
        mask = ids == s["id"]
        entities.append({"name": s["name"], "kind": s["kind"], "from": "coco"})
        labels[mask] = len(entities)
        if s["kind"] != "region":
            taken |= mask
    drawn = []
    for name, rings in finer:
        mask = np.zeros(ids.shape, np.uint8)
        cv2.fillPoly(mask, [r.round().astype(np.int32) for r in rings], 1)
        drawn.append((name, mask.astype(bool)))
    for name, mask in sorted(drawn, key=lambda d: -d[1].sum()):             # the whole before its parts
        free = mask & ~taken
        if len(entities) < 255 and free.sum() > FREE * mask.sum():
            entities.append({"name": name, "kind": "object", "from": "lvis"})
            labels[free] = len(entities)
            taken |= free

    labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    pixels = np.bincount(labels.ravel(), minlength=len(entities) + 1)
    renumber, kept = np.zeros(len(entities) + 1, np.uint8), []
    for old, entity in enumerate(entities, 1):
        if pixels[old] >= MIN_PIXELS:
            renumber[old] = len(kept) + 1
            box = cv2.boundingRect((labels == old).astype(np.uint8))
            kept.append({"id": len(kept) + 1} | entity | {"box": list(box), "pixels": int(pixels[old])})
    return renumber[labels], kept


def has_colour(image: np.ndarray) -> bool:
    """False for a black and white photo, (H, W, 3) uint8: it can't show the colours of its world."""
    return np.percentile(np.ptp(image, axis=2), 99) > GREY


def save(photo: Photo, masks: zipfile.ZipFile, folder: Path, side: int) -> dict | None:
    """Write a photo and its map of entities, long side at most `side` pixels, and return its line of scenes.jsonl.

    None, and no files, for a photo without colours. A photo that is already there in the right size is not downloaded
    again, so a stopped run can go on."""
    scale = min(1.0, side / max(photo.height, photo.width))
    size = (round(photo.width * scale), round(photo.height * scale))
    name = f"{photo.world}/{photo.id:012d}"
    path = folder / f"{name}.jpg"
    stored = cv2.imread(str(path)) if path.exists() else None
    if stored is None or stored.shape[1::-1] != size:
        # the labels were drawn on the pixels as they are in the file, whatever its orientation tag says
        image = cv2.imdecode(np.frombuffer(photo_bytes(photo.split, photo.id), np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image.shape[:2] != (photo.height, photo.width):
            raise ValueError(f"photo {photo.id} is {image.shape[:2]}, its labels {(photo.height, photo.width)}")
        if not has_colour(image):
            return None
        cv2.imwrite(str(path), cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    png = masks.read(f"panoptic_{photo.split}2017/{photo.id:012d}.png")
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).astype(np.int32)
    labels, entities = merge_labels(bgr[..., 2] + 256 * bgr[..., 1] + 65536 * bgr[..., 0], photo.segments,
                                    photo.finer, size)
    cv2.imwrite(str(folder / f"{name}.png"), labels)
    return {"image": f"{name}.jpg", "mask": f"{name}.png", "world": photo.world, "width": size[0], "height": size[1],
            "captions": photo.captions, "licence": photo.licence, "source": photo.source, "entities": entities}


def write_folder(photos: list[Photo], raw: Path, folder: Path, side: int, threads: int) -> None:
    """Fill one of train, val and test. scenes.jsonl is written last: a folder that has it is complete."""
    archives = {s: zipfile.ZipFile(raw / f"panoptic_{s}2017.zip") for s in sorted({p.split for p in photos})}
    for world in {p.world for p in photos}:
        (folder / world).mkdir(parents=True, exist_ok=True)
    lines, step = [], 512
    with ThreadPoolExecutor(threads) as pool:
        for i in range(0, len(photos), step):
            done = pool.map(lambda p: save(p, archives[p.split], folder, side), photos[i:i + step])
            lines += [line for line in done if line]
            seen = min(i + step, len(photos))
            print(f"{folder.name}: {seen}/{len(photos)} photos, {seen - len(lines)} without colours left out", flush=True)
    (folder / "scenes.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), "utf-8")


def read_scenes(folder: Path) -> list[dict]:
    """The lines of a folder's scenes.jsonl, or none if it is not complete."""
    path = folder / "scenes.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.exists() else []


def report(out: Path) -> str:
    """How many photos and objects each world has in each folder."""
    counts = {f: (Counter(), Counter()) for f in ("train", "val", "test")}
    for folder, (photos, objects) in counts.items():
        for s in read_scenes(out / folder):
            photos[s["world"]] += 1
            objects[s["world"]] += sum(e["kind"] == "object" for e in s["entities"])
    worlds = sorted({w for photos, _ in counts.values() for w in photos})
    rows = [f"{'':10}" + "".join(f"{f + ' photos':>14}{'objects':>9}" for f in counts)]
    rows += [f"{w:10}" + "".join(f"{p[w]:14}{o[w]:9}" for p, o in counts.values()) for w in worlds]
    return "\n".join(rows + [f"{'all':10}" + "".join(f"{p.total():14}{o.total():9}" for p, o in counts.values())])


def draw_sheet(out: Path, path: Path, seed: int, columns: int = 5, height: int = 220) -> None:
    """A row per world: random photos of any folder, objects tinted, the four largest named."""
    pools = defaultdict(list)
    for folder in ("train", "val", "test"):
        for s in read_scenes(out / folder):
            pools[s["world"]].append((out / folder, s))
    if not pools:
        raise SystemExit(f"No dataset in {out}. Run this script without --sheet first.")
    rng, rows = np.random.default_rng(seed), []
    for world, pool in sorted(pools.items()):
        tiles = []
        for i in rng.permutation(len(pool))[:columns]:
            folder, s = pool[i]
            image, labels = cv2.imread(str(folder / s["image"])), cv2.imread(str(folder / s["mask"]), 0)
            objects = [e for e in s["entities"] if e["kind"] == "object"]
            for e in objects:
                colour = cv2.cvtColor(np.uint8([[[e["id"] * 47 % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
                mask = labels == e["id"]
                image[mask] = 0.5 * image[mask] + 0.5 * colour
            zoom = height / image.shape[0]
            image = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
            for e in sorted(objects, key=lambda e: -e["pixels"])[:4]:
                at = (int(e["box"][0] * zoom), int((e["box"][1] + e["box"][3] / 2) * zoom))
                for colour, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv2.putText(image, e["name"], at, cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, width, cv2.LINE_AA)
            tiles.append(image)
        row = np.concatenate(tiles, 1)
        cv2.putText(row, world, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(row, world, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(row)
    wide = max(r.shape[1] for r in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate([np.pad(r, ((0, 4), (0, wide - r.shape[1]), (0, 0)), constant_values=255)
                                           for r in rows]))


def get_labels(raw: Path) -> None:
    """Download the four label archives. The masks sit in a zip inside a zip, which is unpacked to be read at random."""
    fetch(LABELS_URL, raw / "annotations_trainval2017.zip")
    for split in ("val", "train"):
        fetch(LVIS_URL.format(split=split), raw / f"lvis_v1_{split}.json.zip")
        inner = raw / f"panoptic_{split}2017.zip"
        if not inner.exists():
            part = inner.with_suffix(".part")
            with zipfile.ZipFile(fetch(PANOPTIC_URL, raw / "panoptic_annotations_trainval2017.zip")) as z:
                with z.open(f"annotations/{inner.name}") as source, part.open("wb") as target:
                    shutil.copyfileobj(source, target, 1 << 22)
            part.replace(inner)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("how much", "photos of each world; -1 = all there are")
    g.add_argument("--train", type=int, default=1000, metavar="N", help="for dataset/train (default: %(default)s)")
    g.add_argument("--val", type=int, default=100, metavar="N", help="for dataset/val (default: %(default)s)")
    g.add_argument("--test", type=int, default=-1, metavar="N", help="for dataset/test (default: %(default)s)")
    g.add_argument("--side", type=int, default=512, help="long side of the stored photos, px (default: %(default)s)")
    g.add_argument("--seed", type=int, default=0, help="which photos a limit keeps (default: %(default)s)")
    g = p.add_argument_group("what and where")
    g.add_argument("--worlds", type=Path, default=ROOT / "configs/worlds.toml",
                   help="the worlds to look for (default: configs/worlds.toml)")
    g.add_argument("--out", type=Path, default=ROOT / "dataset", help="train, val and test go here (default: dataset)")
    g.add_argument("--raw", type=Path, default=ROOT / "dataset/raw",
                   help="label archives, 2.4 GB, are kept here (default: dataset/raw)")
    g.add_argument("--threads", type=int, default=32, help="parallel downloads (default: %(default)s)")
    g.add_argument("--sheet", type=Path, help="only draw examples of the dataset in --out into this picture")
    a = p.parse_args()

    if a.sheet:
        draw_sheet(a.out, a.sheet, a.seed)
        return
    limits = {"train": a.train, "val": a.val, "test": a.test}
    done = [f for f in limits if limits[f] and (a.out / f / "scenes.jsonl").exists()]
    if done:
        raise SystemExit(f"{a.out} already holds {', '.join(done)}. Delete them to build them again, or choose --out.")
    worlds = load_worlds(a.worlds)
    get_labels(a.raw)
    print("reading the labels")
    folders = divide(find_photos(a.raw, "val", worlds) + find_photos(a.raw, "train", worlds), worlds, limits, a.seed)
    add_lvis([p for photos in folders.values() for p in photos], a.raw)
    for folder, photos in folders.items():
        if photos:
            write_folder(photos, a.raw, a.out / folder, a.side, a.threads)
    print(report(a.out))


if __name__ == "__main__":
    main()
