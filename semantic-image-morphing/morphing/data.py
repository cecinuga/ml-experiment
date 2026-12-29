"""Photos in folders, one per domain, and epochs that show as many of each.

    <root>/train/car/*.jpg    <root>/train/dog/*.jpg    and the same under val/ and test/

The folder names are the domains, so two other folders are two other domains. The names are used for balance and to
pick pairs to morph, never by the loss: a car is only ever asked to become itself again.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import v2

from .config import DataCfg
from .pictures import read_photo, to_tensor, write_picture

SPLITS = ("train", "val", "test")
DRAWN = {"train": 32, "val": 8, "test": 8}                  # drawn pictures per domain, see `draw_dataset`


class Photos(Dataset):
    """The photos of one split: item i is ((3, size, size) float32 in [-1, 1], number of its domain)."""

    def __init__(self, folder: str | Path, size: int, transform: v2.Transform | None = None) -> None:
        """The files are square already. transform: from the uint8 picture on disk, (3, H, H), to the item."""
        self.folder, self.size, self.transform = Path(folder), size, transform
        names = {d.name: sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
                 for d in sorted(self.folder.glob("*")) if d.is_dir()}
        self.domains = [name for name, paths in names.items() if paths]
        if len(self.domains) < 2:
            raise ValueError(f"{self.folder} needs photos in two folders or more, one per domain, and has "
                             f"{len(self.domains)}. scripts/get_dataset.py makes them")
        self.paths = [p for name in self.domains for p in names[name]]
        self.domain = torch.tensor([i for i, name in enumerate(self.domains) for _ in names[name]])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        image = read_photo(self.paths[i])
        x = self.transform(torch.from_numpy(image).permute(2, 0, 1)) if self.transform else to_tensor(image, self.size)
        return x, int(self.domain[i])

    def of_domain(self, domain: int) -> Tensor:
        """The positions of a domain's photos."""
        return (self.domain == domain).nonzero()[:, 0]


class BalancedSampler(Sampler[int]):
    """Epochs with every photo of the smallest domain once and as many of each other one, drawn anew every time.

    Without this an epoch would hold four cars per dog, and the network would spend its few latent numbers on cars.
    """

    def __init__(self, domain: Tensor, generator: torch.Generator) -> None:
        self.groups = [(domain == d).nonzero()[:, 0] for d in domain.unique()]
        self.each = min(len(g) for g in self.groups)
        self.generator = generator

    def __len__(self) -> int:
        return self.each * len(self.groups)

    def __iter__(self) -> Iterator[int]:
        chosen = torch.cat([g[torch.randperm(len(g), generator=self.generator)[:self.each]] for g in self.groups])
        yield from chosen[torch.randperm(len(chosen), generator=self.generator)].tolist()


def augmentation(cfg: DataCfg) -> v2.Transform:
    """From a uint8 picture to a training one in [-1, 1]: a slightly smaller random square, mirrored half of the time,
    with mild colour changes if asked."""
    jitter = [v2.ColorJitter(*[cfg.jitter] * 3)] if cfg.jitter else []
    return v2.Compose([
        v2.RandomResizedCrop(cfg.image_size, scale=(cfg.crop_area, 1.0), ratio=(1.0, 1.0), antialias=True),
        v2.RandomHorizontalFlip(cfg.flip), *jitter,
        v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5] * 3, [0.5] * 3)])


def train_loader(cfg: DataCfg, batch_size: int, seed: int) -> DataLoader:
    """Shuffled, balanced, augmented batches. The last, incomplete one is dropped: batch norm would read its mean and
    spread off a handful of pictures."""
    photos = Photos(Path(cfg.root) / "train", cfg.image_size, augmentation(cfg))
    order = BalancedSampler(photos.domain, torch.Generator().manual_seed(seed))
    if len(order) < batch_size:
        raise ValueError(f"an epoch has {len(order)} photos, fewer than one batch: train.batch_size={batch_size}")
    return DataLoader(photos, batch_size, sampler=order, num_workers=cfg.workers, drop_last=True,
                      generator=torch.Generator().manual_seed(seed), persistent_workers=cfg.workers > 0)


def load_all(photos: Photos) -> Tensor:
    """(N, 3, S, S): every picture of a split that is small enough to keep in memory, such as val and test."""
    out = torch.empty(len(photos), 3, photos.size, photos.size)
    for i in range(len(photos)):
        out[i] = photos[i][0]
    return out


# ---------------------------------------------------------------------------- drawn pictures, for tests


def _car(canvas: np.ndarray, rng: np.random.Generator) -> None:
    """A side view: body, cabin, two wheels."""
    s = canvas.shape[0]
    x, y, w = s * rng.uniform(.08, .16), s * rng.uniform(.45, .55), s * rng.uniform(.68, .76)
    paint, h = rng.integers(60, 256, 3).tolist(), s * .2
    cabin = np.array([(x + .2 * w, y), (x + .32 * w, y - h * .8), (x + .7 * w, y - h * .8), (x + .85 * w, y)])
    cv2.fillPoly(canvas, [cabin.round().astype(np.int32)], paint)
    cv2.rectangle(canvas, (round(x), round(y)), (round(x + w), round(y + h)), paint, cv2.FILLED)
    for at in (.22, .78):
        cv2.circle(canvas, (round(x + at * w), round(y + h)), round(s * .09), (25, 25, 25), cv2.FILLED, cv2.LINE_AA)


def _dog(canvas: np.ndarray, rng: np.random.Generator) -> None:
    """A face from the front: head, two ears, eyes, nose."""
    s = canvas.shape[0]
    x, y, r = s * rng.uniform(.44, .56), s * rng.uniform(.48, .56), s * rng.uniform(.26, .32)
    fur = (rng.uniform(.5, 1) * np.array([235, 190, 140])).round().tolist()
    dark = [round(c * .6) for c in fur]
    for side in (-1, 1):
        cv2.ellipse(canvas, (round(x + side * r), round(y - .3 * r)), (round(.3 * r), round(.7 * r)), -20 * side, 0, 360,
                    dark, cv2.FILLED, cv2.LINE_AA)
    cv2.ellipse(canvas, (round(x), round(y)), (round(r), round(1.15 * r)), 0, 0, 360, fur, cv2.FILLED, cv2.LINE_AA)
    for dx, dy, size in ((-.4, -.2, .14), (.4, -.2, .14), (0, .4, .2)):
        cv2.circle(canvas, (round(x + dx * r), round(y + dy * r)), round(size * r), (20, 20, 20), cv2.FILLED, cv2.LINE_AA)


def draw_dataset(root: str | Path, size: int = 64, seed: int = 0) -> None:
    """Fill `root` with drawn cars and dogs in the folders `Photos` expects: enough to run everything end to end
    without a download, and to learn from in a test. A root that has its last picture is left as it is."""
    root = Path(root)
    if (root / SPLITS[-1] / "dog" / f"{DRAWN[SPLITS[-1]] - 1:03d}.png").exists():
        return
    rng = np.random.default_rng(seed)
    for split in SPLITS:
        for name, draw in (("car", _car), ("dog", _dog)):
            for i in range(DRAWN[split]):
                canvas = np.full((size, size, 3), rng.integers(90, 200, 3), np.uint8)
                draw(canvas, rng)
                write_picture(root / split / name / f"{i:03d}.png", canvas)
