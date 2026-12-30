"""Shared fixtures: a tiny drawn dataset in the format of get_dataset.py, and frozen networks with random weights.
Nothing is downloaded or read."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "utils"))

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"         # tests never reach the network
os.environ.pop("MLFLOW_TRACKING_URI", None)             # nor a server that this machine is set up for
torch.set_num_threads(1)

from wtm.pretrained import Autoencoder  # noqa: E402

GROUND = {"city": (90, 90, 95), "beach": (225, 205, 150)}                           # sRGB
THINGS = {"city": ("car", (200, 40, 40)), "beach": ("boat", (40, 80, 200))}
WORDS = {"city": "cars on a busy street", "beach": "boats near the sandy ocean"}


def draw_photo(world: str, rng: np.random.Generator, h: int = 120, w: int = 160) -> tuple[np.ndarray, np.ndarray, list]:
    """Sky over ground, a person and two of the world's things: the photo, its map and its entities."""
    horizon = int(h * rng.uniform(0.35, 0.5))
    photo, ids = np.zeros((h, w, 3), np.uint8), np.ones((h, w), np.uint8)
    photo[:horizon] = (150, 190, 235)
    photo[horizon:] = GROUND[world]
    ids[horizon:] = 2
    name, colour = THINGS[world]
    names = [("sky", "region"), ("road" if world == "city" else "sand", "region")]
    for n, (what, paint, bw, bh) in enumerate((("person", (240, 200, 60), 14, 34), (name, colour, 36, 20),
                                               (name, colour, 30, 18)), 3):
        x, foot = int(rng.integers(22 + 38 * (n - 3), 30 + 38 * (n - 3))), int(rng.integers(horizon + 38, h - 2))
        outline = np.array([[x, foot], [x, foot - bh // 2], [x + bw // 3, foot - bh], [x + bw, foot - bh], [x + bw, foot]])
        cv2.fillPoly(photo, [outline], paint)
        cv2.fillPoly(ids, [outline], n)
        names.append((what, "object"))
    photo = np.clip(photo + rng.normal(0, 4, photo.shape), 0, 255).astype(np.uint8)
    return photo, ids, [{"id": i, "name": n, "kind": k} for i, (n, k) in enumerate(names, 1)]


@pytest.fixture(scope="session")
def dataset(tmp_path_factory) -> Path:
    """train: 12 photos of each of two worlds, val: 4."""
    root, rng = tmp_path_factory.mktemp("dataset"), np.random.default_rng(0)
    for split, count in (("train", 12), ("val", 4)):
        lines = []
        for world in GROUND:
            (root / split / world).mkdir(parents=True)
            for i in range(count):
                photo, ids, entities = draw_photo(world, rng)
                cv2.imwrite(str(root / split / world / f"{i}.jpg"), photo[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98])
                cv2.imwrite(str(root / split / world / f"{i}.png"), ids)
                lines.append({"image": f"{world}/{i}.jpg", "mask": f"{world}/{i}.png", "world": world,
                              "captions": [WORDS[world]], "entities": entities})
        (root / split / "scenes.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    return root


@pytest.fixture(scope="session")
def cfg(dataset, tmp_path_factory):
    """A config for seconds of training on the drawn dataset."""
    from wtm.config import load_config

    out = tmp_path_factory.mktemp("runs")
    cfg = load_config(ROOT / "configs/smoke.toml")
    cfg.data.dir, cfg.data.cache_dir = str(dataset), str(out / "cache")
    cfg.data.train_scenes, cfg.data.val_scenes, cfg.data.scene_side, cfg.data.crop_side = 12, 4, 128, 48
    cfg.transfer.pool = 2                                   # so that 4 steps make batches and use them again
    cfg.model.width, cfg.model.blocks = 32, 4
    cfg.run.tracking_uri, cfg.run.ckpt_dir = f"sqlite:///{out}/mlflow.db", str(out / "checkpoints")
    cfg.run.threads, cfg.run.precision = 1, "float32"
    return cfg


class Quarters(Autoencoder):
    """Stands in for TAEF1, which a test must not download: a latent is the mean colour of the 4 quarters of its 8 x 8
    pixels, and 4 zeros. Random weights would not do, their latents say nothing about the picture."""

    def __init__(self, *_, **__):
        super().__init__(pretrained=False)

    def encode(self, picture):
        x = F.pixel_unshuffle(F.avg_pool2d(picture, 4), 2) * 2 - 1
        return torch.cat([x, x.new_zeros(len(x), 4, *x.shape[2:])], 1)

    def decode(self, latent):
        return F.interpolate(F.pixel_shuffle((latent[:, :12] + 1) / 2, 2), scale_factor=4.0)


@pytest.fixture(scope="session")
def autoencoder():
    return Quarters()


@pytest.fixture(scope="session")
def photos(cfg):
    return drawn_photos(cfg, "train", 12)


@pytest.fixture(scope="session")
def val_photos(cfg):
    return drawn_photos(cfg, "val", 4)


def drawn_photos(cfg, split: str, per_world: int):
    from wtm import data

    torch.manual_seed(0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "Autoencoder", Quarters)
        return data.load_photos(cfg.data, split, per_world, precision="float32", pretrained=False)


@pytest.fixture(scope="session")
def net(cfg, photos):
    """Untrained networks, with their closed-form parts solved."""
    from wtm.training import Networks

    torch.manual_seed(0)
    net = Networks(cfg.model).eval().requires_grad_(False)
    net.purpose.fit(photos.entities)
    return net


@pytest.fixture(scope="session")
def worlds(net, photos):
    from wtm.store import build_worlds

    return build_worlds(photos, net.purpose)
