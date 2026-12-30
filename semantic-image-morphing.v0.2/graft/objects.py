"""Find the object of a photo without labels and without training.

1. **Cut.** Every cell of a coarse grid is a node, and two nodes are linked if their deep features agree. The
   normalised cut (Shi and Malik, 2000) splits the graph in two so that few links are cut and neither side is tiny: the
   signs of the second eigenvector of the graph's Laplacian. This is TokenCut (Wang et al., 2022) with the features of
   a convolutional network in place of a transformer's.
2. **Choose.** The side that touches the rim of the photo less is the object.
3. **Refine.** GrabCut (Rother et al., 2004) moves the coarse outline to the nearest border between two colours.

It takes the most different thing for the object. In a crowded photo that may be another one: then give an outline.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .features import Features

NODES = 32                  # nodes per side of the grid. More see finer shapes, and cost with the 6th power
WEAK = 1e-5                 # weight of the link between two places that disagree: keeps the graph in one piece
BAND = 20                   # pixels on both sides of the coarse outline that GrabCut may change, in a photo of 256
SMALLEST = 0.01             # share of the photo below which GrabCut's answer is not believed


def split(features: Features, photo: Tensor) -> Tensor:
    """(3, H, W) in [0, 1] -> (32, 32) bool: the side of the normalised cut that is the object."""
    maps = features(photo[None], last="relu5_3")
    parts = [F.interpolate(maps[n], (NODES, NODES), mode="bilinear", antialias=True) for n in ("relu4_3", "relu5_3")]
    f = torch.cat([F.normalize(p - p.mean((2, 3), keepdim=True), dim=1) for p in parts], 1)[0].flatten(1).T
    f = F.normalize(f).double()
    links = torch.where(f @ f.T > 0, 1.0, WEAK).double()
    scale = links.sum(1).rsqrt()
    laplacian = torch.eye(len(f), dtype=torch.float64) - scale[:, None] * links * scale
    second = torch.linalg.eigh(laplacian).eigenvectors[:, 1] * scale
    side = (second > second.mean()).view(NODES, NODES)
    rim = torch.cat([side[0], side[-1], side[1:-1, 0], side[1:-1, -1]]).double().mean()
    inner = side[NODES // 4:-NODES // 4, NODES // 4:-NODES // 4].double().mean()
    return ~side if rim > inner else side


def largest_piece(mask: np.ndarray) -> np.ndarray:
    """(H, W) bool without everything but its largest connected piece."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if count > 1 else mask


def refine(photo: np.ndarray, coarse: np.ndarray) -> np.ndarray:
    """GrabCut in a band around the outline of `coarse`, (H, W) bool. photo: (H, W, 3) uint8."""
    band = max(1, round(BAND * len(photo) / 256))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)
    guess = np.where(coarse, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    guess[cv2.erode(coarse.astype(np.uint8), brush) > 0] = cv2.GC_FGD
    guess[cv2.dilate(coarse.astype(np.uint8), brush) == 0] = cv2.GC_BGD
    cv2.setRNGSeed(0)                       # GrabCut starts with a random clustering
    cv2.grabCut(photo, guess, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    fine = largest_piece((guess == cv2.GC_FGD) | (guess == cv2.GC_PR_FGD))
    return fine if fine.mean() > SMALLEST else coarse


@torch.inference_mode()
def find_object(features: Features, photo: np.ndarray, size: int = 256) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (H, W) bool. The search runs on the photo squeezed to size x size."""
    h, w = photo.shape[:2]
    small = cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA)
    side = split(features, torch.from_numpy(small).permute(2, 0, 1).float() / 255)
    coarse = cv2.resize(side.numpy().astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR) > 0.5
    coarse = largest_piece(coarse)
    if not SMALLEST < coarse.mean() < 1 - SMALLEST:
        raise ValueError("found no object: everything in this photo looks alike. Give its outline or a box")
    fine = refine(small, coarse).astype(np.float32)
    return cv2.resize(fine, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5


def object_in_box(photo: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """(H, W, 3) uint8, (left, top, right, bottom) in pixels -> (H, W) bool: GrabCut takes everything outside the box
    for background and finds out which parts of the inside look different from it."""
    h, w = photo.shape[:2]
    left, top, right, bottom = max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)
    if right - left < 2 or bottom - top < 2:
        raise ValueError(f"the box {box} has no area in a photo of {w} x {h}")
    whole = np.zeros((h, w), bool)
    whole[top:bottom, left:right] = True
    if whole.all():
        return whole                        # no background to learn from
    guess = np.zeros((h, w), np.uint8)
    cv2.setRNGSeed(0)
    cv2.grabCut(photo, guess, (left, top, right - left, bottom - top), np.zeros((1, 65)), np.zeros((1, 65)), 5,
                cv2.GC_INIT_WITH_RECT)
    fine = largest_piece((guess == cv2.GC_FGD) | (guess == cv2.GC_PR_FGD))
    return fine if fine.sum() > 0.05 * whole.sum() else whole
