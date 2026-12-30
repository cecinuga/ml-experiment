"""Photos of anything, and training examples cut from them. No label is read, not even a file name.

An example is made of two random crops of one photo. The first is the shape: its crop is the *truth*, and the network
gets it in wrong colours. The second is the look: the same things in the right colours, but somewhere else, larger or
smaller, turned and perhaps mirrored. The network has to fetch the look from there, and the answer is known.

The other training pairs need no example of their own: they are the crops of two different photos of the batch.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from stwm_utils.data import IMAGE_EXTS, list_files, read_image, resize_short, write_image
from stwm_utils.testing import texture
from torch import Tensor
from torch.utils.data import Dataset

from .config import DataCfg

DRAWN = {"train": 24, "val": 8}             # drawn pictures, see `draw_dataset`


class Views(Dataset):
    """Item i: (a, b, truth), crops of photo i, (3, size, size) float32 in [0, 1]. `a` is `truth` in wrong colours."""

    def __init__(self, cfg: DataCfg, split: str) -> None:
        self.cfg, self.files = cfg, list_files([Path(cfg.root) / split], IMAGE_EXTS)
        if not self.files:
            raise ValueError(f"no photos in {Path(cfg.root) / split}. scripts/get_dataset.py downloads them")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor]:
        rng = np.random.default_rng(int(torch.randint(2**31, ())))          # follows torch's seed, in every worker
        photo = resize_short(read_image(self.files[i]), round(1.5 * self.cfg.size / self.cfg.zoom ** 0.5))
        truth, b = (crop(photo, self.cfg, rng) for _ in range(2))
        return tuple(torch.from_numpy(x).permute(2, 0, 1) for x in (wrong_colours(truth, rng), b, truth))


def crop(photo: np.ndarray, cfg: DataCfg, rng: np.random.Generator) -> np.ndarray:
    """A random square of (H, W, 3) uint8, turned a little, mirrored half of the time -> (size, size, 3) float32 in
    [0, 1]. Corners outside the photo are filled with its reflection."""
    h, w = photo.shape[:2]
    side = rng.uniform(cfg.zoom, 1) * min(h, w)
    x, y = rng.uniform(side / 2, w - side / 2), rng.uniform(side / 2, h - side / 2)
    move = cv2.getRotationMatrix2D((x, y), rng.uniform(-cfg.turn, cfg.turn), cfg.size / side)
    move[:, 2] += cfg.size / 2 - x, cfg.size / 2 - y
    if side > cfg.size:                     # warpAffine reads 2 x 2 pixels, too few when it shrinks
        photo = cv2.GaussianBlur(photo, (0, 0), 0.4 * side / cfg.size)
    out = cv2.warpAffine(photo, move, (cfg.size, cfg.size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return np.ascontiguousarray(out[:, ::-1] if rng.random() < 0.5 else out, np.float32) / 255


def wrong_colours(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A picture (H, W, 3) in [0, 1] after a random mix of its channels, some of them inverted, and a random curve."""
    mix = np.eye(3) * rng.uniform(0, 1) + rng.uniform(-0.6, 0.9, (3, 3))
    out = x @ mix.T.astype(np.float32)
    out = (out - out.min()) / (np.ptp(out) + 1e-3)
    return (out ** rng.uniform(0.5, 2)).astype(np.float32)


def draw_dataset(root: str | Path, seed: int = 0) -> None:
    """Fill `root` with textures of 96 x 128 pixels, enough to run everything end to end without a download. A root
    that has photos is left as it is."""
    for split, count in DRAWN.items():
        if not list_files([Path(root) / split], IMAGE_EXTS):
            for i in range(count):
                write_image(Path(root) / split / f"{i:03d}.png", texture(96, 128, seed + i + 1000 * (split == "val")))
