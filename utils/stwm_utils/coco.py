"""COCO 2017: where its photos and labels are, and how to read them without filling the memory.

Used by the scripts that build a dataset from it (WorldSwap's streets, the worlds of the world transfer models). The
photos keep their Flickr licences, so they are downloaded and never redistributed. The labels are CC BY 4.0, those of
LVIS too, which labels the same photos with 1,203 finer categories.
"""

from __future__ import annotations

import http.client
import io
import json
import re
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org"
LABELS_URL = COCO_URL + "/annotations/annotations_trainval2017.zip"
PANOPTIC_URL = COCO_URL + "/annotations/panoptic_annotations_trainval2017.zip"
PHOTO_URL = COCO_URL + "/{split}2017/{id:012d}.jpg"
LVIS_URL = "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_{split}.json.zip"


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


def photo_bytes(split: str, photo_id: int, tries: int = 4) -> bytes:
    """The JPEG file of a photo of `split`2017 ("train" or "val"). Waits longer after each failure, then raises."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(PHOTO_URL.format(split=split, id=photo_id), timeout=30) as r:
                return r.read()
        except (OSError, http.client.HTTPException):    # the second: a connection that broke off in the middle
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise ValueError("tries must be at least 1")
