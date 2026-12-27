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
import shutil
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np

COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org"
LABELS_URL = COCO_URL + "/annotations/annotations_trainval2017.zip"
PANOPTIC_URL = COCO_URL + "/annotations/panoptic_annotations_trainval2017.zip"
PHOTO_URL = COCO_URL + "/{split}2017/{id:012d}.jpg"
LVIS_URL = "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_{split}.json.zip"


def fetch(url: str, path: Path, tries: int = 4) -> Path:
    """Download `url` to `path` unless it is there.

    What has arrived is kept in `<path>.part`, which gets the final name once it is whole. After a broken connection, or
    in the next run of a script that was stopped, the download goes on from the end of that piece. It gives up after
    `tries` failures in a row that brought nothing new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part, failures = path.with_suffix(path.suffix + ".part"), 0
    while not path.exists():
        before = part.stat().st_size if part.exists() else 0
        try:
            _fetch_rest(url, part)
            part.replace(path)
        except (OSError, http.client.HTTPException):
            failures = 0 if part.exists() and part.stat().st_size > before else failures + 1
            if failures >= tries:
                raise
            time.sleep(2 ** failures)
    return path


def _fetch_rest(url: str, part: Path) -> None:
    """Add to `part` the bytes of `url` that it lacks. A piece older than the file on the server is not used."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
        total = int(r.headers["Content-Length"])
        changed = parsedate_to_datetime(r.headers["Last-Modified"]).timestamp()
    have = part.stat().st_size if part.exists() else 0
    if have > total or have and part.stat().st_mtime < changed:
        have = 0
    if have < total:
        print(f"downloading {url}, " + (f"going on at {have / 1e6:.0f} of " if have else "") + f"{total / 1e6:.0f} MB",
              flush=True)
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        with urllib.request.urlopen(request, timeout=30) as r:
            with part.open("ab" if have and r.status == 206 else "wb") as f:    # 206: the server sends only the rest
                shutil.copyfileobj(r, f, 1 << 20)
    if part.stat().st_size != total:
        raise ConnectionError(f"{url} broke off at {part.stat().st_size} of {total} bytes")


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
