"""How alike are two objects of the same kind? COCO photos against the drawn worlds.

The drawn benchmark is only a fair rehearsal if its objects vary as much as real ones. This compares silhouettes, each
stretched to its own box: the overlap (IoU) of random pairs of one kind, and of an object with the best of n others.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtm.worlds import CROP, PARTS, PURPOSES, VARIETY, make_worlds, paint, parts_of  # noqa: E402

URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
MEMBER = "annotations/instances_val2017.json"
SHOWN = ("car", "bus", "truck", "bicycle", "bench", "chair", "potted plant", "traffic light", "stop sign", "person",
         "horse", "bird")


def coco_silhouettes(archive: Path, min_area: float) -> dict[str, np.ndarray]:
    """Per category, (N, CROP, CROP) bool: whole objects (no border contact, no crowds) larger than min_area pixels."""
    with zipfile.ZipFile(archive) as z:
        data = json.loads(z.read(MEMBER))
    names = {c["id"]: c["name"] for c in data["categories"]}
    size = {i["id"]: (i["width"], i["height"]) for i in data["images"]}
    out = defaultdict(list)
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        width, height = size[a["image_id"]]
        if a["iscrowd"] or a["area"] < min_area or x < 2 or y < 2 or x + w > width - 2 or y + h > height - 2:
            continue
        big = np.zeros((4 * CROP, 4 * CROP), np.uint8)                      # drawn four times larger, then averaged
        scale = np.array([4 * CROP / w, 4 * CROP / h])
        polygons = [((np.reshape(p, (-1, 2)) - [x, y]) * scale).round().astype(np.int32) for p in a["segmentation"]]
        cv2.fillPoly(big, polygons, 1)
        out[names[a["category_id"]]].append(cv2.resize(big * 255, (CROP, CROP), interpolation=cv2.INTER_AREA) > 127)
    return {k: np.stack(v) for k, v in out.items() if len(v) >= 40}


def drawn_silhouettes(worlds: int, each: int, variety: float) -> dict[str, np.ndarray]:
    """The same for the drawn worlds: `each` objects of every purpose of every world, individuals `variety` apart."""
    table = make_worlds(worlds, 1000)
    g = torch.Generator().manual_seed(0)
    axis = (torch.arange(CROP) + 0.5) / CROP * 2 - 1
    y, x = (a.expand(each, CROP, CROP) for a in torch.meshgrid(axis, axis, indexing="ij"))
    out = {}
    for w in range(worlds):
        for i, purpose in enumerate(PURPOSES):
            parts = parts_of(table, torch.full((each,), w), torch.full((each,), i),
                             variety * torch.randn(each, PARTS, 7, generator=g))
            out[f"{purpose} {w}"] = (paint(*parts, x, y, torch.full((each, 2), CROP / 2))[1] > 0.5).numpy()
    return out


def overlaps(masks: np.ndarray) -> np.ndarray:
    """IoU of every pair, (N, N)."""
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    both = flat @ flat.T
    area = flat.sum(1)
    return both / (area[:, None] + area[None] - both)


def row(masks: np.ndarray, rng: np.random.Generator, banks: tuple[int, ...]) -> list[float]:
    """Mean IoU of random pairs, then of an object with the best of n random others for each n of `banks`."""
    masks = masks[rng.permutation(len(masks))[:400]]
    iou = overlaps(masks)
    np.fill_diagonal(iou, np.nan)
    out = [float(np.nanmean(iou))]
    for n in banks:
        best = [np.nanmax(r[rng.permutation(np.flatnonzero(~np.isnan(r)))[:n]]) for r in iou]
        out.append(float(np.mean(best)))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=f"data (CC BY 4.0): {URL}",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive", type=Path, help="annotations_trainval2017.zip")
    p.add_argument("--min-area", type=float, default=32 * 32, help="smallest object, in pixels. Default: %(default)s")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    banks = (5, 20)
    print(f"{'kind':18}{'objects':>8}{'two of them':>13}" + "".join(f"{f'best of {n}':>12}" for n in banks))
    coco = coco_silhouettes(a.archive, a.min_area)
    rows = {k: row(v, rng, banks) for k, v in coco.items()}
    for k in SHOWN:
        if k in rows:
            print(f"{k:18}{len(coco[k]):8}{rows[k][0]:13.2f}" + "".join(f"{v:12.2f}" for v in rows[k][1:]))
    tables = [(f"COCO, {len(rows)} kinds", list(rows.values()), sum(map(len, coco.values())))]
    for variety in (1.0, VARIETY):
        drawn = [row(v, rng, banks) for v in drawn_silhouettes(20, 40, variety).values()]
        tables.append((f"drawn, variety {variety:g}", drawn, len(drawn) * 40))
    for label, values, n in tables:
        print(f"{label:18}{n:8}{np.mean(values, 0)[0]:13.2f}" + "".join(f"{v:12.2f}" for v in np.mean(values, 0)[1:]))


if __name__ == "__main__":
    main()
