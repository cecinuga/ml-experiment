"""Build the photos: cars and dog faces, cut to squares, in dataset/train, dataset/val and dataset/test.

Cars come from Stanford Cars, where the car fills the photo: the largest square in the middle is enough. Dogs come from
the Oxford-IIIT Pet dataset, which gives a box around the head for 2,498 of its dogs: the square around it puts the face
in the same place in every picture. Both are ready-made archives that are only read here, never unpacked.

Every run first looks at what is on the disk and then does only what is missing, so it can be stopped anywhere and
started again. The names of the chosen photos are in chosen.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from stwm_utils.coco import fetch
from stwm_utils.scripting import grid_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from morphing.pictures import read_photo, square, write_picture  # noqa: E402

MIRROR = "https://s3.amazonaws.com/fast-ai-imageclas/"      # fast.ai's copies: Stanford's own links are dead
ARCHIVES = {"car": "stanford-cars.tgz", "dog": "oxford-iiit-pet.tgz"}
HELD_OUT = 250          # photos of each domain in val, and as many in test
HEAD_MARGIN = 1.25      # the dataset's boxes cut the ears off; a quarter more shows the whole face
MIN_SIDE = 64           # pixels: a smaller square would have to be invented to fill the network's input
QUALITY = 95            # of the stored JPEGs
COPY_BITS = 56          # of 256: photos whose fingerprints differ by less count as one, saved or cropped twice. Looked at
                        # by eye, every true copy is below 51. So are different cars on the same white background, and
                        # leaving a hundred of those out of 7,900 costs nothing
EXAMPLES = """examples:
  uv run scripts/get_dataset.py                                # downloads 2.8 GB, keeps 110 MB, about 3 minutes
  uv run scripts/get_dataset.py                                # again: checks it, and makes only what is missing
  uv run scripts/get_dataset.py --check                        # only say what is there
  uv run scripts/get_dataset.py --sheet outputs/dataset.jpg    # look at it: random photos of each folder"""


@dataclass(frozen=True)
class Found:
    """A photo of an archive that can be used."""
    member: str                                             # its name in the archive
    box: tuple[int, int, int, int] | None = None            # of the head; None = the whole photo
    test_only: bool = False


def members(archive: Path) -> Iterator[tuple[str, bytes]]:
    """(name, content) of every file of a .tgz, one at a time, in the order of the archive."""
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if item.isfile():
                yield item.name, tar.extractfile(item).read()


def decode(data: bytes) -> np.ndarray | None:
    """A JPEG as (H, W, 3) uint8 BGR, or None if it can't be read. The pixels as they are in the file, whatever its
    orientation tag says: the boxes were drawn on those."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def find_cars(names: list[str]) -> list[Found]:
    """Every photo. Stanford's own test split is only ever used for testing."""
    return [Found(n, test_only="/cars_test/" in n) for n in names if n.endswith(".jpg")]


def head_box(xml: bytes) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the head, from a PASCAL VOC file."""
    box = ElementTree.fromstring(xml).find("object/bndbox")
    return tuple(int(box.find(side).text) for side in ("xmin", "ymin", "xmax", "ymax"))


def find_dogs(archive: Path) -> list[Found]:
    """The dogs whose head has a box, half of the dataset's. It writes cats with a capital letter."""
    found = []
    for name, data in members(archive):
        path = Path(name)
        if path.suffix == ".xml" and path.stem[0].islower():
            found.append(Found(f"oxford-iiit-pet/images/{path.stem}.jpg", head_box(data)))
    return found


def divide(found: list[Found], seed: int, held_out: int) -> dict[str, list[Found]]:
    """A random split with `held_out` photos in val and in test. The photos that are only for testing go to `test`
    before the others, and to no other folder."""
    order = np.random.default_rng(seed).permutation(len(found))
    shuffled = [found[i] for i in order]
    shuffled.sort(key=lambda f: not f.test_only)            # stable: keeps the random order inside each group
    test, rest = shuffled[:held_out], [f for f in shuffled[held_out:] if not f.test_only]
    return {"train": rest[held_out:], "val": rest[:held_out], "test": test}


def stored(out: Path, split: str, domain: str, member: str) -> Path:
    """The file of a photo in the dataset, given its name in the archive."""
    return out / split / domain / f"{Path(member).stem}.jpg"


def cut(archive: Path, wanted: dict[str, tuple[Path, Found]], side: int) -> set[str]:
    """Write the squares of `wanted` ({member: (file, photo)}). Returns the members too small or broken to be used."""
    unusable = set()
    for name, data in members(archive):
        if name not in wanted:
            continue
        path, found = wanted[name]
        image = decode(data)
        patch = None if image is None else square(image, found.box, HEAD_MARGIN if found.box else 1.0)
        if patch is None or len(patch) < MIN_SIDE:
            unusable.add(name)
            continue
        patch = cv2.resize(patch, (side, side), interpolation=cv2.INTER_AREA if len(patch) > side else cv2.INTER_CUBIC)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")                    # a run that is killed must not leave half a photo
        part.write_bytes(cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes())
        part.replace(path)
    return unusable


def fingerprints(path: Path) -> np.ndarray:
    """(2, 256) bool, of a picture and of its mirror image: is a pixel brighter than its left neighbour, on a grid of
    17 x 16? It survives another size, brightness or JPEG quality."""
    grid = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    return np.stack([(g[:, 1:] > g[:, :-1]).ravel() for g in (grid, grid[:, ::-1])])


def find_copies(files: dict[str, list[Path]]) -> list[Path]:
    """The photos that test already holds, or val: a network that has trained on them would be scored on its memory.
    Both archives hold a few photos twice."""
    marks = {split: np.array([fingerprints(p) for p in paths]) for split, paths in files.items()}
    copies = []
    for split, held_out in (("val", marks["test"]), ("train", np.concatenate([marks["test"], marks["val"]]))):
        for path, mark in zip(files[split], marks[split]):
            if (mark[0] != held_out).sum(2).min() < COPY_BITS:
                copies.append(path)
    return copies


def missing(out: Path, choice: dict, domain: str) -> dict[str, tuple[Path, Found]]:
    """The chosen photos of a domain that are not on the disk."""
    files = {}
    for split in ("train", "val", "test"):
        for member, box in choice.get(domain, {}).get(split, []):
            path = stored(out, split, domain, member)
            if not path.exists():
                files[member] = (path, Found(member, tuple(box) if box else None))
    return files


def describe(out: Path, choice: dict) -> str:
    """What is on the disk, in words."""
    rows = [f"{out} holds:"]
    for domain in ARCHIVES:
        counts = ", ".join(f"{len(list((out / split / domain).glob('*.jpg')))} {split}" for split in
                           ("train", "val", "test"))
        lost = len(missing(out, choice, domain))
        state = "not chosen yet" if domain not in choice else f"{lost} to make" if lost else "complete"
        rows.append(f"  {domain}  {counts}: {state}")
    return "\n".join(rows)


def build(out: Path, side: int, seed: int) -> None:
    """Make what is missing. chosen.json is written before the photos of a domain, so a stopped run goes on."""
    record = out / "chosen.json"
    choice = json.loads(record.read_text("utf-8")) if record.exists() else {"side": side, "seed": seed}
    if (choice["side"], choice["seed"]) != (side, seed):
        raise SystemExit(f"{out} was made with --side {choice['side']} --seed {choice['seed']}. Use those, or another "
                         "--out")
    for domain, name in ARCHIVES.items():
        if domain in choice and not missing(out, choice, domain):
            continue
        archive = fetch(MIRROR + name, out / "raw" / name)
        if domain not in choice:
            print(f"{domain}: reading the names in {name}", flush=True)
            found = find_dogs(archive) if domain == "dog" else find_cars([n for n, _ in members(archive)])
            choice[domain] = {split: [(f.member, f.box) for f in photos] for split, photos in
                              divide(found, seed, HELD_OUT).items()}
            out.mkdir(parents=True, exist_ok=True)
            record.write_text(json.dumps(choice), "utf-8")
        wanted = missing(out, choice, domain)
        print(f"{domain}: cutting {len(wanted)} photos", flush=True)
        unusable = cut(archive, wanted, side)
        files = {split: [path for m, _ in photos if (path := stored(out, split, domain, m)).exists()]
                 for split, photos in choice[domain].items()}
        copies = find_copies(files)
        for path in copies:
            path.unlink()
        print(f"{domain}: left out {len(unusable)} smaller than {MIN_SIDE} pixels or broken, and {len(copies)} copies "
              "of held-out photos")
        # chosen.json forgets them, or every run would look for them again
        choice[domain] = {split: [(m, b) for m, b in photos if stored(out, split, domain, m).exists()]
                          for split, photos in choice[domain].items()}
        record.write_text(json.dumps(choice), "utf-8")


def draw_sheet(out: Path, path: Path, seed: int, columns: int = 12) -> None:
    """Two random rows of each domain in each folder."""
    rng, rows = np.random.default_rng(seed), []
    for split in ("train", "val", "test"):
        for domain in ARCHIVES:
            files = sorted((out / split / domain).glob("*.jpg"))
            if len(files) < 2 * columns:
                raise SystemExit(f"{out / split / domain} is not complete: run this script without --check first")
            pictures = [read_photo(files[i]) for i in rng.choice(len(files), 2 * columns, replace=False)]
            rows += [pictures[:columns], pictures[columns:]]
    write_picture(path, grid_image(rows))
    print(f"wrote {path}")


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("the dataset")
    g.add_argument("--out", type=Path, default=ROOT / "dataset", help="folder to fill. Default: dataset/ of this project")
    g.add_argument("--side", type=int, default=128, help="side of the stored squares, in pixels. Default: %(default)s, "
                   "which serves networks of 64 and of 128")
    g.add_argument("--seed", type=int, default=0, help="which photos are held out. Default: %(default)s")
    g = p.add_argument_group("look only")
    g.add_argument("--check", action="store_true", help="say what is on the disk and stop. Default: off")
    g.add_argument("--sheet", type=Path, metavar="FILE", help="draw random photos of every folder. Default: none")
    return p.parse_args()


def main() -> None:
    a = parse()
    if not a.check:
        build(a.out, a.side, a.seed)
    record = a.out / "chosen.json"
    print(describe(a.out, json.loads(record.read_text("utf-8")) if record.exists() else {}))
    if a.sheet:
        draw_sheet(a.out, a.sheet, a.seed)


if __name__ == "__main__":
    main()
