"""Entity extraction: a photo and its map become a list of entities, all described in the same way.

An entity is an *object* (a car, a person: it has an outline) or a *region* (road, sky: it has a surface and takes the
outline of the place where it lies). Each one is cut out onto a square canvas, and its *frame* says where that canvas
lies in the scene. The frame is the invariant part of the geometry, position and size: the networks never see it change.

The map comes from the dataset (COCO's and LVIS's masks), so this toy does not test a segmenter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

from .config import DataCfg

MIN_REGION = 0.02                       # share of the scene that a region must cover to be an entity
MIN_COVER = 0.15                        # share of its canvas that an entity must cover: less is a wire, or a remainder
GREY = 118                              # sRGB of 18% grey, what surrounds the cut-out of an object
MIRRORS = 5                             # rounds in which the surface of a region is continued over its canvas


@dataclass
class Entities:
    """N entities, of one scene or of many. Lengths are shares of the scene's side, 0 to 1."""
    crop: Tensor                        # (N, 4, K, K) uint8 sRGB and mask; outside, GREY or the region continued
    frame: Tensor                       # (N, 4) centre x, y and half width, half height of the canvas
    box: Tensor                         # (N, 4) left, top, right, bottom of what is visible
    region: Tensor                      # (N,) bool
    whole: Tensor                       # (N,) bool: does not touch the border of the scene
    label: Tensor                       # (N,) uint8: its number in the map of its scene, from 1; objects come first
    light: Tensor                       # (N, 5) l of its scene and its own s (light.py)
    pose: Tensor                        # (N, 3) (pose.py); 0 for regions
    look: Tensor                        # (N, 1280) what it looks like to MobileNetV2
    scene: Tensor                       # (N,) which scene it is in
    names: list[str]                    # for people, tables and scores; no network reads them

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: Tensor) -> "Entities":
        """The entities of an integer or bool index."""
        index = index.nonzero()[:, 0] if index.dtype == torch.bool else index
        picked = {f.name: getattr(self, f.name)[index] for f in fields(self) if f.name != "names"}
        return replace(self, **picked, names=[self.names[i] for i in index.tolist()])

    def to(self, device: torch.device) -> "Entities":
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self) if f.name != "names"})


@dataclass
class Cut:
    """What `read_scene` finds in one photo, before any network looks at it."""
    image: np.ndarray                   # (S, S, 3) uint8 RGB, the middle square of the photo
    labels: np.ndarray                  # (S, S) uint8: 0 where no entity is, n for entity n - 1 below; objects first
    crops: np.ndarray                   # (N, K, K, 4) uint8
    frames: np.ndarray                  # (N, 4) float32
    boxes: np.ndarray                   # (N, 4) float32
    region: np.ndarray                  # (N,) bool
    names: list[str]
    line: dict                          # its line of scenes.jsonl


def read_lines(folder: Path) -> list[dict]:
    """The scenes of a folder written by scripts/get_dataset.py."""
    path = folder / "scenes.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run scripts/get_dataset.py first, or point data.dir at the dataset.")
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def continued(picture: np.ndarray, known: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 with the surface of a region spread over the pixels that are not `known`, (H, W) bool.

    A pixel d away from the region gets what lies d behind its outline, as in a mirror: more grass next to grass. In
    rounds, because a mirror shows no more than is there; what is left after the last one gets the nearest colour."""
    if not known.any():
        return picture
    out, known = picture.copy(), known.copy()
    at = np.stack(np.indices(known.shape), -1)
    for last in (False,) * MIRRORS + (True,):
        if known.all():
            break
        _, label = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        place = np.zeros((label.max() + 1, 2), int)
        place[label[known]] = at[known]
        nearest = place[label]
        source = nearest if last else (2 * nearest - at).clip(0, np.array(known.shape) - 1)
        found = ~known & known[source[..., 0], source[..., 1]]
        out[found] = out[source[found, 0], source[found, 1]]
        known |= found
    return out


def _canvas(image: np.ndarray, mask: np.ndarray, frame: tuple[float, float, float, float], side: int,
            is_region: bool) -> np.ndarray:
    """The (side, side, 4) cut-out of `mask` seen through a window: centre x, y and half width, height in pixels."""
    cx, cy, hx, hy = frame
    zoom = np.float32([[side / (2 * hx), 0, side / 2 - 0.5 - (cx - 0.5) * side / (2 * hx)],
                       [0, side / (2 * hy), side / 2 - 0.5 - (cy - 0.5) * side / (2 * hy)]])
    shrink = max(1.0, min(2 * hx, 2 * hy) / side)                   # blurred first, or thin parts would flicker
    if shrink > 1.5:
        image, mask = (cv2.GaussianBlur(x, (0, 0), 0.4 * shrink) for x in (image, mask))
    rgb = cv2.warpAffine(image, zoom, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(mask, zoom, (side, side), flags=cv2.INTER_LINEAR, borderValue=0)
    if is_region:
        rgb = continued(rgb, alpha > 250)
    else:
        rgb = np.where(alpha[..., None] > 0, rgb, GREY).astype(np.uint8)
    return np.dstack([rgb, alpha])


def read_scene(folder: Path, line: dict, cfg: DataCfg) -> Cut:
    """The middle square of a photo and its entities: the largest objects, then the largest regions."""
    photo = cv2.cvtColor(cv2.imread(str(folder / line["image"])), cv2.COLOR_BGR2RGB)
    ids = cv2.imread(str(folder / line["mask"]), cv2.IMREAD_UNCHANGED)
    side = min(ids.shape)
    top, left = (ids.shape[0] - side) // 2, (ids.shape[1] - side) // 2
    photo, ids = photo[top:top + side, left:left + side], ids[top:top + side, left:left + side]
    small = cv2.resize(ids, (cfg.scene_side, cfg.scene_side), interpolation=cv2.INTER_NEAREST)
    labels = np.zeros_like(small)
    crops, frames, boxes, region, names = [], [], [], [], []
    room = {False: cfg.max_objects, True: cfg.max_regions}
    pixels = np.bincount(ids.ravel(), minlength=256)
    for e in sorted(line["entities"], key=lambda e: (e["kind"] == "region", -pixels[e["id"]])):
        is_region, area = e["kind"] == "region", pixels[e["id"]] / side ** 2
        if not room[is_region] or not area:
            continue
        mask = (ids == e["id"]).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if (area < MIN_REGION if is_region else max(w, h) < cfg.min_side * side):
            continue
        half = (w / 2, h / 2) if is_region else (max(w, h) / 2,) * 2
        crop = _canvas(photo, mask * 255, (x + w / 2, y + h / 2, *half), cfg.crop_side, is_region)
        if crop[..., 3].mean() < MIN_COVER * 255 or not (small == e["id"]).any():
            continue
        room[is_region] -= 1
        crops.append(crop)
        frames.append(((x + w / 2) / side, (y + h / 2) / side, half[0] / side, half[1] / side))
        boxes.append((x / side, y / side, (x + w) / side, (y + h) / side))
        region.append(is_region)
        names.append(e["name"])
        labels[small == e["id"]] = len(names)
    image = cv2.resize(photo, (cfg.scene_side, cfg.scene_side),
                       interpolation=cv2.INTER_AREA if side > cfg.scene_side else cv2.INTER_LINEAR)
    k = cfg.crop_side
    return Cut(image, labels, np.stack(crops) if crops else np.zeros((0, k, k, 4), np.uint8),
               np.float32(frames).reshape(-1, 4), np.float32(boxes).reshape(-1, 4), np.array(region, bool), names, line)
