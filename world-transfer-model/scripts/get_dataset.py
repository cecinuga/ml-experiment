"""Build the photo dataset of the world transfer models: photos sorted by world, with every object cut out and named.

A world is a kind of place whose entities belong together. No public dataset is sorted that way, so COCO 2017 is: the
captions say which world a photo shows and the labelled pixels confirm it (`configs/worlds.toml`). Entities come from
two sets of labels on the same photos. COCO's panoptic masks name every pixel (cars, people, but also sand and trees),
LVIS adds what COCO has no name for, such as street lamps and carriages.

Three rules keep the split honest. Test photos come from COCO's validation split, so a network that started from
COCO's training photos has not seen them. No photo is in two folders. And some worlds are only in the test folder.

Every run first looks at what is on the disk and then does only what is missing, in three steps: choose the photos
(chosen.json), download them, draw their maps (scenes.jsonl). So a run can be stopped anywhere and started again.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import shutil
import tomllib
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
FOLDERS = {"train": "train", "val": "train", "test": "val"}         # and the split of COCO 2017 their photos come from
DEFAULTS = {"train": 1000, "val": 100, "test": -1, "side": 512, "seed": 0}      # of the first run in a folder
ARCHIVES = {"annotations_trainval2017.zip": LABELS_URL, "panoptic_annotations_trainval2017.zip": PANOPTIC_URL,
            "lvis_v1_val.json.zip": LVIS_URL.format(split="val"),
            "lvis_v1_train.json.zip": LVIS_URL.format(split="train")}
RESPELLED = {"window-blind": "window blind", "playingfield": "playing field"}      # no rule of plain_name fits them
EXAMPLES = """examples:
  uv run scripts/get_dataset.py                                   # 1.5 GB of labels, 1.4 GB of photos, minutes
  uv run scripts/get_dataset.py                                   # again: checks it, and downloads only what is missing
  uv run scripts/get_dataset.py --check                           # only say what is there
  uv run scripts/get_dataset.py --train -1                        # more: every photo that shows one of the worlds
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

    @property
    def name(self) -> str:
        """Its place in a folder, without the ending."""
        return f"{self.world}/{self.id:012d}"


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

    Test photos come from COCO's validation split, the others from its training split. `val` is filled before `train`,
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


def write_whole(path: Path, data: bytes) -> None:
    """Write a file under another name first, so that a run that is killed never leaves half of it under this one."""
    part = path.with_suffix(path.suffix + ".part")
    part.write_bytes(data)
    part.replace(path)


def is_whole(path: Path) -> bool:
    """The picture is there and has the bytes that end every JPEG or PNG, which one that was cut off has lost."""
    if not path.exists():
        return False
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 8))
        return f.read().endswith(b"\xff\xd9" if path.suffix == ".jpg" else b"IEND\xaeB`\x82")


def read_choice(out: Path) -> dict:
    """The settings of the last run and the photos it chose for each folder, or {} before the first."""
    path = out / "chosen.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def read_colourless(out: Path) -> set[str]:
    """The ids of the photos that turned out black and white. They leave no other trace, so they are written down."""
    path = out / "colourless.txt"
    return set(path.read_text("utf-8").split()) if path.exists() else set()


def lost_photos(out: Path, folder: str, choice: dict) -> list[str]:
    """The chosen photos of a folder that have to be downloaded: not on the disk, or not whole."""
    colourless = read_colourless(out)
    return [n for n in choice.get(folder, []) if n[-12:] not in colourless and not is_whole(out / folder / f"{n}.jpg")]


def is_complete(out: Path, folder: str, choice: dict) -> bool:
    """scenes.jsonl lists exactly the chosen photos, and each has its photo and its map."""
    colourless, scenes = read_colourless(out), read_scenes(out / folder)
    return ([s["image"] for s in scenes] == [f"{n}.jpg" for n in choice.get(folder, []) if n[-12:] not in colourless]
            and all(is_whole(out / folder / s[k]) for s in scenes for k in ("image", "mask")))


def describe(out: Path, raw: Path, settings: dict) -> str:
    """What is on the disk, in words, and how the settings differ from those it was built with."""
    choice = read_choice(out)
    there = [name for name in ARCHIVES if (raw / name).exists()]
    pieces = [(name, raw / f"{name}.part") for name in ARCHIVES if name not in there]
    rows = [f"{out} holds:", f"  labels  {len(there)} of {len(ARCHIVES)} archives" + "".join(
        f", {piece.stat().st_size / 1e6:.0f} MB of {name}" for name, piece in pieces if piece.exists())]
    for folder in FOLDERS:
        stored = len(list((out / folder).glob("*/*.jpg")))
        if not choice:
            state = f"{stored} photos"
        elif is_complete(out, folder, choice):
            state = f"{stored} photos, complete"
        else:
            lost = len(lost_photos(out, folder, choice))
            state = f"{stored} photos, " + (f"{lost} to download" if lost else "maps to draw")
        rows.append(f"  {folder:6}  {state}")
    if spare := len(list((out / "spare").glob("*/*.jpg"))):
        rows.append(f"  spare   {spare} photos, for other options")
    if changed := [k for k in settings if choice and choice["settings"].get(k) != settings[k]]:
        rows.append(f"Changed since the last run: {', '.join(changed)}")
    return "\n".join(rows)


def arrange(out: Path, choice: dict) -> None:
    """Move the photos on the disk to the folders they are chosen for, and those that are not chosen now to spare/.

    So other options never cost a download twice, and train, val and test hold what is chosen and nothing else."""
    place = {n[-12:]: f"{folder}/{n}" for folder in FOLDERS for n in choice[folder]}
    moved = 0
    for path in [p for folder in (*FOLDERS, "spare") for p in (out / folder).glob("*/*.jpg")]:
        target = out / f"{place.get(path.stem, f'spare/{path.parent.name}/{path.stem}')}.jpg"
        if target != path:
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
            path.with_suffix(".png").unlink(missing_ok=True)                # its map is drawn again when it is needed
            moved += target.is_relative_to(out / "spare")
    if moved:
        print(f"{moved} photos are not chosen now. They wait in {out / 'spare'}")


@contextmanager
def workers(threads: int | None = None) -> Iterator[ThreadPoolExecutor]:
    """A pool of threads that drops its queue when the run is stopped, instead of finishing it first."""
    pool = ThreadPoolExecutor(threads)
    try:
        yield pool
    finally:
        pool.shutdown(cancel_futures=True)


def stored_size(height: int, width: int, side: int) -> tuple[int, int]:
    """(width, height) of a photo whose long side is at most `side` pixels."""
    scale = min(1.0, side / max(height, width))
    return round(width * scale), round(height * scale)


def download(out: Path, lost: list[tuple[str, str]], side: int, threads: int) -> None:
    """Store the photos of `lost`, pairs of folder and name, with a long side of at most `side` pixels."""
    def get(item: tuple[str, str]) -> bool:
        folder, name = item
        # the labels were drawn on the pixels as they are in the file, whatever its orientation tag says
        image = cv2.imdecode(np.frombuffer(photo_bytes(FOLDERS[folder], int(name[-12:])), np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if not has_colour(image):
            return False
        image = cv2.resize(image, stored_size(*image.shape[:2], side), interpolation=cv2.INTER_AREA)
        write_whole(out / folder / f"{name}.jpg",
                    cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes())
        return True

    for parent in {(out / folder / name).parent for folder, name in lost}:
        parent.mkdir(parents=True, exist_ok=True)
    with workers(threads) as pool:
        for i, ((_, name), colour) in enumerate(zip(lost, pool.map(get, lost)), 1):
            if not colour:
                with (out / "colourless.txt").open("a", encoding="utf-8") as f:
                    f.write(name[-12:] + "\n")
            if i % 500 == 0 or i == len(lost):
                print(f"downloaded {i} of {len(lost)} photos", flush=True)


def refuse_other_side(out: Path, folders: dict[str, list[Photo]], side: int) -> None:
    """Stop if a folder without chosen.json, from before this script wrote one, holds photos of another size."""
    stored = [(max(p.height, p.width), p, path) for f, photos in folders.items() for p in photos
              if is_whole(path := out / f / f"{p.name}.jpg")]
    if stored:
        _, p, path = max(stored, key=lambda s: s[0])                        # a small photo has the same size anywhere
        if cv2.imread(str(path)).shape[1::-1] != stored_size(p.height, p.width, side):
            raise SystemExit(f"The photos in {out} are not of --side {side}. Choose another --out.")


def draw_map(photo: Photo, masks: zipfile.ZipFile, folder: Path, side: int) -> dict:
    """Write the map of entities of a stored photo and return its line of scenes.jsonl."""
    path, size = folder / f"{photo.name}.jpg", stored_size(photo.height, photo.width, side)
    stored = cv2.imread(str(path))
    if stored is None or stored.shape[1::-1] != size:
        raise SystemExit(f"{path} is not a photo of {size[0]} x {size[1]} pixels, as its labels ask. Delete it and run "
                         "the same command again.")
    png = masks.read(f"panoptic_{photo.split}2017/{photo.id:012d}.png")
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).astype(np.int32)
    labels, entities = merge_labels(bgr[..., 2] + 256 * bgr[..., 1] + 65536 * bgr[..., 0], photo.segments,
                                    photo.finer, size)
    write_whole(folder / f"{photo.name}.png", cv2.imencode(".png", labels)[1].tobytes())
    return {"image": f"{photo.name}.jpg", "mask": f"{photo.name}.png", "world": photo.world, "width": size[0],
            "height": size[1], "captions": photo.captions, "licence": photo.licence, "source": photo.source,
            "entities": entities}


def write_scenes(photos: list[Photo], raw: Path, folder: Path, side: int) -> None:
    """Draw the maps of a folder whose photos are there. scenes.jsonl is written last: a folder that has it is done."""
    archives = {s: zipfile.ZipFile(raw / f"panoptic_{s}2017.zip") for s in sorted({p.split for p in photos})}
    with workers() as pool:
        lines = list(pool.map(lambda p: draw_map(p, archives[p.split], folder, side), photos))
    folder.mkdir(parents=True, exist_ok=True)
    write_whole(folder / "scenes.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode())
    print(f"{folder.name}: drew the maps of {len(photos)} photos", flush=True)


def read_scenes(folder: Path) -> list[dict]:
    """The lines of a folder's scenes.jsonl, or none if it is not complete."""
    path = folder / "scenes.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.exists() else []


def report(out: Path) -> str:
    """How many photos and objects each world has in each folder."""
    counts = {f: (Counter(), Counter()) for f in FOLDERS}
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
    for folder in FOLDERS:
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
    for name, url in ARCHIVES.items():
        fetch(url, raw / name)
    for split in ("val", "train"):
        inner = raw / f"panoptic_{split}2017.zip"
        if not inner.exists():
            part = inner.with_suffix(".part")
            with zipfile.ZipFile(raw / "panoptic_annotations_trainval2017.zip") as z:
                with z.open(f"annotations/{inner.name}") as source, part.open("wb") as target:
                    shutil.copyfileobj(source, target, 1 << 22)
            part.replace(inner)


def choose(raw: Path, worlds: list[World], limits: dict[str, int], seed: int) -> dict[str, list[Photo]]:
    """The photos of each folder with COCO's labels, out of the archives. The same settings choose the same photos."""
    get_labels(raw)
    print("reading the labels", flush=True)
    return divide(find_photos(raw, "val", worlds) + find_photos(raw, "train", worlds), worlds, limits, seed)


def build(out: Path, raw: Path, worlds: Path, options: dict[str, int], threads: int, check: bool = False) -> None:
    """Make train, val and test in `out` what the settings ask for, doing only what is not done yet.

    options: those of DEFAULTS that were given. The others keep the value of the last run."""
    choice, folders = read_choice(out), None
    settings = DEFAULTS | choice.get("settings", {}) | options | {
        "worlds": tomllib.loads(worlds.read_text("utf-8")), "rules": [DOUBT, MAX_SHARE, FREE, MIN_PIXELS]}
    limits, side, seed = {f: settings[f] for f in FOLDERS}, settings["side"], settings["seed"]
    print(describe(out, raw, settings))
    if check:
        return
    if choice and choice["settings"]["side"] != side:
        raise SystemExit(f"The photos in {out} have a long side of {choice['settings']['side']} pixels. "
                         f"For --side {side} choose another --out; --raw {raw} shares the labels.")
    if choice.get("settings") != settings:
        folders = choose(raw, load_worlds(worlds), limits, seed)
        if not choice:
            refuse_other_side(out, folders, side)
        new = {"settings": settings} | {f: [p.name for p in photos] for f, photos in folders.items()}
        for f in FOLDERS:                                                   # a list that is out of date goes first
            if not choice or choice["settings"]["rules"] != settings["rules"] or choice[f] != new[f]:
                (out / f / "scenes.jsonl").unlink(missing_ok=True)
        choice = new
        out.mkdir(parents=True, exist_ok=True)
        write_whole(out / "chosen.json", json.dumps(choice).encode())
    arrange(out, choice)
    lost = [(f, name) for f in FOLDERS for name in lost_photos(out, f, choice)]
    if lost:
        download(out, lost, side, threads)
    todo = [f for f in FOLDERS if not is_complete(out, f, choice)]
    if todo:
        folders, colourless = folders or choose(raw, load_worlds(worlds), limits, seed), read_colourless(out)
        photos = {f: [p for p in folders[f] if p.name[-12:] not in colourless] for f in todo}
        add_lvis([p for f in todo for p in photos[f]], raw)
        for f in todo:
            write_scenes(photos[f], raw, out / f, side)
    if not lost and not todo:
        print("Everything is there: nothing to download.")
    print(report(out))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("how much", "photos of each world; -1 = all there are, 0 = none. An option that is left "
                             "out keeps the value of the last run")
    for name, text in {"train": "for dataset/train", "val": "for dataset/val", "test": "for dataset/test",
                       "side": "long side of the stored photos, px", "seed": "which photos a limit keeps"}.items():
        g.add_argument(f"--{name}", type=int, metavar="N", help=f"{text} (first run: {DEFAULTS[name]})")
    g = p.add_argument_group("what and where")
    g.add_argument("--worlds", type=Path, default=ROOT / "configs/worlds.toml",
                   help="the worlds to look for (default: configs/worlds.toml)")
    g.add_argument("--out", type=Path, default=ROOT / "dataset", help="train, val and test go here (default: dataset)")
    g.add_argument("--raw", type=Path, default=ROOT / "dataset/raw",
                   help="label archives, 2.4 GB, are kept here (default: dataset/raw)")
    g.add_argument("--threads", type=int, default=32, help="parallel downloads (default: %(default)s)")
    g.add_argument("--check", action="store_true", help="only say what is there and what is missing")
    g.add_argument("--sheet", type=Path, help="only draw examples of the dataset in --out into this picture")
    a = p.parse_args()

    if a.sheet:
        draw_sheet(a.out, a.sheet, a.seed or 0)
        return
    try:
        build(a.out, a.raw, a.worlds, {k: v for k, v in vars(a).items() if k in DEFAULTS and v is not None}, a.threads,
              a.check)
    except (KeyboardInterrupt, OSError, http.client.HTTPException) as e:
        raise SystemExit(f"\nStopped: {str(e) or type(e).__name__}\n"
                         "Run the same command again, it goes on from here.") from e


if __name__ == "__main__":
    main()
