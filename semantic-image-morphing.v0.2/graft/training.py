"""Train the painter, recorded in MLflow.

A batch holds two kinds of pairs. In the smaller part A and B are crops of one photo and the answer is known: this
teaches how real pictures look, and to fetch every colour from B. In the larger part they are two photos that have
nothing to do with each other, and nobody knows the answer: this teaches what the painter is for, with the losses that
the slow way of `transfer.py` minimises picture by picture. The painter learns to land near that minimum in one step.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stwm_utils.data import to_uint8
from stwm_utils.scripting import grid_image
from stwm_utils.tracking import Run
from stwm_utils.training import cosine_lr, keep_freed_memory
from torch import Tensor, nn
from torch.utils.data import DataLoader

from . import losses
from .config import Config, LossCfg
from .data import Views, draw_dataset
from .features import CELL, Features, Maps, grid, pick
from .matching import copy, match
from .painter import Painter
from .transfer import PIECES

VAL_PAIRS = 16              # photos whose neighbours in the list are their B
VAL_KEEP = 0.5              # the middle of what the painter trains on
DESCRIPTION = """The **painter** turns patches of photo B, copied into the layout of photo A, into a picture with the \
shape of A and the look of B. It trains on photos of anything, without labels.

`val/loss` is the loss on pairs of photos that it never trains on; it must be below `val/mosaic_loss`, the loss of the \
copied patches without any painting. The images show A, B, the patches, and the painting with keep = 0, 0.5 and 1."""


def build_painter(cfg: Config) -> Painter:
    """The painter a config describes, with random weights from torch's global generator."""
    return Painter(cfg.model.width, cfg.model.blocks, cfg.run.bfloat16)


def different_photos(y: Tensor, maps_y: Maps, maps_a: Maps, b: Tensor, maps_b: Maps, chosen: Tensor, keep: Tensor,
                     cfg: LossCfg) -> dict[str, Tensor]:
    """The weighted parts of the loss of pairs without a known answer."""
    return {"copied": losses.copied(maps_y, maps_b, chosen), "texture": cfg.texture * losses.textures(maps_y, maps_b),
            "colour": cfg.colour * losses.colours(y, b),
            "shape": cfg.shape * (keep * losses.shape(maps_y, maps_a)).mean()}


def match_whole(maps_a: Maps, maps_b: Maps, pieces: int | Tensor) -> Tensor:
    """In training everything in a photo is its object."""
    everything = torch.ones(len(maps_a["relu3_3"]), 1, *grid(maps_a))
    return match(maps_a, maps_b, everything, everything, pieces)


def step_loss(painter: Painter, features: Features, batch: list[Tensor], same: int, cfg: Config) -> dict[str, Tensor]:
    """The weighted parts of a training batch's loss. batch: `data.Views`; its first `same` rows keep their own B, the
    others get the B of the row before, which is another photo."""
    a, b, truth = batch
    n = len(a)
    a = torch.cat([a[:same], truth[same:]])                                 # a real photo needs no wrong colours
    b = torch.cat([b[:same], b[same:].roll(1, 0)])
    keep = torch.cat([torch.ones(same), torch.rand(n - same)])              # with keep < 1 the truth is out of reach
    pieces = torch.randint(0, cfg.train.pieces_max + 1, (n,))
    with torch.no_grad():
        maps_a, maps_b, maps_truth = features(a), features(b), features(truth[:same])
        chosen = match_whole(maps_a, maps_b, pieces)
    y = painter(a, maps_a, b, maps_b, chosen, keep)
    maps_y, rest = features(y), slice(same, None)
    parts = {"same": cfg.loss.same * losses.same_photo(y[:same], pick(maps_y, slice(same)), truth[:same], maps_truth)}
    return parts | different_photos(y[rest], pick(maps_y, rest), pick(maps_a, rest), b[rest], pick(maps_b, rest),
                                    chosen[rest], keep[rest], cfg.loss)


@torch.no_grad()
def validate(painter: Painter, features: Features, photos: Tensor, cfg: LossCfg) -> tuple[dict[str, float], np.ndarray]:
    """The loss with keep = 0.5 when each photo (N, 3, S, S) takes the look of the next one, next to the loss of the
    patches as they are, and a sheet of the first six pairs. The random places of the losses are the same every time."""
    sums: dict[str, float] = {}
    rows = []
    with torch.random.fork_rng(devices=[]):
        for i in range(len(photos)):
            torch.manual_seed(i)
            a, b = photos[i:i + 1], photos[(i + 1) % len(photos)][None]
            maps_a, maps_b = features(a), features(b)
            chosen = match_whole(maps_a, maps_b, PIECES)
            mosaic = copy(b, chosen, grid(maps_a), CELL)
            painted = [painter(a, maps_a, b, maps_b, chosen, torch.tensor([k])).clamp(0, 1) for k in (0.0, VAL_KEEP, 1.0)]
            for name, y in (("mosaic_", mosaic), ("", painted[1])):
                torch.manual_seed(i)
                parts = different_photos(y, features(y), maps_a, b, maps_b, chosen, torch.tensor([VAL_KEEP]), cfg)
                for part, value in (parts | {"loss": sum(parts.values())}).items():
                    sums[name + part] = sums.get(name + part, 0) + value.item() / len(photos)
            if i < 6:
                rows.append([to_uint8(x[0]) for x in (a, b, mosaic, *painted)])
    return sums, grid_image(rows)


def endless(loader: DataLoader) -> Iterator[list[Tensor]]:
    while True:
        yield from loader


def train(cfg: Config) -> Path:
    """Train one painter. Returns the path of its checkpoint, which is written at every validation."""
    torch.set_num_threads(cfg.run.threads or os.cpu_count())
    keep_freed_memory()
    torch.manual_seed(cfg.run.seed)
    if cfg.data.drawn:
        draw_dataset(cfg.data.root)
    features = Features(pretrained=not cfg.data.drawn, bfloat16=cfg.run.bfloat16)   # drawn = no download at all
    painter = build_painter(cfg)
    held_out = Views(cfg.data, "val")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        photos = torch.stack([held_out[i][2] for i in range(min(VAL_PAIRS, len(held_out)))])
    loader = DataLoader(Views(cfg.data, "train"), cfg.train.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.data.workers, persistent_workers=cfg.data.workers > 0,
                        generator=torch.Generator().manual_seed(cfg.run.seed))
    if not len(loader):
        raise ValueError("fewer training photos than train.batch_size")
    same = min(max(1, round(cfg.train.batch_size * cfg.train.same_share)), cfg.train.batch_size - 1)
    opt = torch.optim.AdamW(painter.parameters(), cfg.train.lr, betas=(0.9, 0.99), weight_decay=cfg.train.weight_decay)
    floor = cfg.train.lr_min / cfg.train.lr
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_lr(s, cfg.train.warmup, cfg.train.steps, floor))
    path = Path(cfg.run.ckpt_dir) / f"{cfg.run_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)

    with Run(cfg.run.tracking_uri, cfg.run_name, cfg.run.experiment, asdict(cfg), DESCRIPTION, tags=["graft"]) as run:
        run.add_model("painter", painter)
        run.add_model("vgg16", features, source="torchvision, ImageNet", role="features, frozen")
        since = time.perf_counter()
        for step, batch in zip(range(cfg.train.steps), endless(loader)):
            parts = step_loss(painter, features, batch, same, cfg)
            loss = sum(parts.values())
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(painter.parameters(), cfg.train.grad_clip)
            opt.step()
            last = step == cfg.train.steps - 1
            if step % cfg.train.log_every == 0 or last:
                run.log({"train/loss": loss.item(), "train/lr": schedule.get_last_lr()[0], "train/grad_norm": norm.item()}
                        | {f"train/{name}": value.item() for name, value in parts.items()}, step, cfg.train.steps)
            schedule.step()
            if (step + 1) % cfg.train.eval_every == 0 or last:
                scores, sheet = validate(painter, features, photos, cfg.loss)
                run.log({f"val/{name}": value for name, value in scores.items()}, step)
                run.log_image("painted", sheet, step)
                print(f"{cfg.run_name} step {step + 1}: " + " ".join(f"{k} {v:.3f}" for k, v in scores.items())
                      + f" ({(time.perf_counter() - since) / (step + 1):.2f} s per step)", flush=True)
                if not math.isfinite(scores["loss"]):
                    raise RuntimeError(f"the loss is {scores['loss']} after step {step + 1}: lower train.lr")
                torch.save({"config": asdict(cfg), "step": step + 1, "val": scores, "state": painter.state_dict()}, path)
        run.set_gate("better than the bare patches", "pass" if scores["loss"] < scores["mosaic_loss"] else "fail",
                     scores["loss"], f"below {scores['mosaic_loss']:.3f}")
    return path


def load_painter(path: str | Path, bfloat16: bool = False) -> tuple[Painter, Config]:
    """The painter of a checkpoint written by `train`, in eval mode, and the settings it was trained with."""
    kept = torch.load(path, weights_only=True)
    cfg = Config()
    for section, values in kept["config"].items():
        for name, value in values.items():
            setattr(getattr(cfg, section), name, value)
    painter = Painter(cfg.model.width, cfg.model.blocks, bfloat16)
    painter.load_state_dict(kept["state"])
    return painter.eval().requires_grad_(False), cfg
