"""One training run: the loop of docs/specification.md, sections 5 and 6, recorded in MLflow.

No labels and no pairs. A car must become itself again and so must a dog; that a point between them decodes to
something in between is never asked for. It follows from the noise on the codes and from the pull toward one shared
Gaussian.

The checkpoint is the epoch with the lowest validation loss, always measured with the full beta, so that epochs from
before and after the warm-up can be compared.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from stwm_utils.metrics import psnr
from stwm_utils.scripting import grid_image
from stwm_utils.tracking import Run
from stwm_utils.training import keep_freed_memory

from .config import Config, LossCfg
from .data import Photos, draw_dataset, load_all, train_loader
from .interpolate import morph
from .losses import PerceptualDistance, beta_at, kl_per_dimension, squared_error
from .model import BetaVAE
from .pictures import enlarge, to_uint8

USED_NATS = 0.01            # a latent dimension with less KL than this says the same about every picture
VAL_BATCH = 128
SHOWN = 4                   # pictures and pairs in the images that MLflow gets
DESCRIPTION = """A convolutional **beta-VAE** that learns to redraw cars and dogs from {d} numbers. Walking in a \
straight line, or an arc, between the numbers of a car and those of a dog gives a morph.

`val/loss` is the negative ELBO on photos it never trains on, and picks the checkpoint. `val/psnr` is how close the \
reconstructions are, in dB. `val/kl` must stay above 0 and `val/used_dimensions` too: at 0 the posterior has collapsed \
and every picture comes out as the same average.

The images `morph` show a validation car becoming a validation dog, a row per pair."""


def build_model(cfg: Config) -> BetaVAE:
    """The network a config describes, with random weights from torch's global generator."""
    return BetaVAE(cfg.data.image_size, cfg.model.latent_dim, cfg.model.width)


def loss_terms(net: BetaVAE, x: Tensor, cfg: LossCfg, perceptual: PerceptualDistance | None, beta: float,
               bfloat16: bool = False) -> tuple[Tensor, dict[str, Tensor]]:
    """The loss of a batch in [-1, 1], and its parts: `recon` (squared error), `kl`, `kl_per_dimension`, and
    `perceptual` if that term is on. The parts are without their weights, in the units of `morphing/losses.py`."""
    with torch.autocast("cpu", torch.bfloat16, enabled=bfloat16):
        x_hat, mu, logvar = net(x)
    x_hat, per_dimension = x_hat.float(), kl_per_dimension(mu.float(), logvar.float())
    terms = {"recon": squared_error(x_hat, x), "kl": per_dimension.sum(), "kl_per_dimension": per_dimension}
    loss = terms["recon"] + beta * terms["kl"]
    if perceptual is not None:
        with torch.autocast("cpu", torch.bfloat16, enabled=bfloat16):
            distance = perceptual(x_hat, x)
        terms["perceptual"] = distance.float() * x[0].numel()
        loss = loss + cfg.perceptual * terms["perceptual"]
    return loss, terms


@torch.no_grad()
def validate(net: BetaVAE, pictures: Tensor, cfg: LossCfg, perceptual: PerceptualDistance | None,
             bfloat16: bool) -> dict[str, float]:
    """The loss with the full beta on held-out pictures, its parts, the PSNR of the reconstructions from the mean codes,
    and how many latent dimensions are used. The noise is the same in every call."""
    net.eval()
    totals: dict[str, Tensor] = {}
    rebuilt = torch.empty_like(pictures)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for i in range(0, len(pictures), VAL_BATCH):
            x = pictures[i:i + VAL_BATCH]
            loss, terms = loss_terms(net, x, cfg, perceptual, cfg.beta, bfloat16)
            for name, value in ({"loss": loss} | terms).items():
                totals[name] = totals.get(name, 0) + value * len(x) / len(pictures)
            rebuilt[i:i + VAL_BATCH] = net.decode(net.encode(x)[0])
    net.train()
    used = (totals.pop("kl_per_dimension") > USED_NATS).sum().item()
    return {name: value.item() for name, value in totals.items()} | {
        "psnr": float(psnr((rebuilt + 1) / 2, (pictures + 1) / 2)), "used_dimensions": used}


def pairs_sheet(net: BetaVAE, photos: Photos, pictures: Tensor, zoom: int = 2) -> np.ndarray:
    """The first photos of the first two domains: a row per pair, with the photo, its morph and the other photo."""
    net.eval()
    first, second = (photos.of_domain(d)[:SHOWN] for d in (0, 1))
    rows = [[x_a, *morph(net, x_a, x_b, 8), x_b] for x_a, x_b in zip(pictures[first], pictures[second])]
    net.train()
    return grid_image([[enlarge(to_uint8(x), zoom) for x in row] for row in rows])


def train(cfg: Config) -> Path:
    """Train one network, recorded in MLflow. Returns the path of its checkpoint."""
    torch.set_num_threads(cfg.run.threads or os.cpu_count())
    keep_freed_memory()
    torch.manual_seed(cfg.run.seed)
    if cfg.data.drawn:
        draw_dataset(cfg.data.root)
    loader = train_loader(cfg.data, cfg.train.batch_size, cfg.run.seed)
    photos = Photos(Path(cfg.data.root) / "val", cfg.data.image_size)
    held_out = load_all(photos).contiguous(memory_format=torch.channels_last)
    net = build_model(cfg).to(memory_format=torch.channels_last)
    perceptual = None
    if cfg.loss.perceptual:
        perceptual = PerceptualDistance().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), cfg.train.lr, weight_decay=cfg.train.weight_decay)
    steps = cfg.train.epochs * len(loader)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, cfg.train.lr_min)

    path = Path(cfg.run.ckpt_dir) / f"{cfg.run_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    best, step, clipped = float("inf"), 0, 0
    with Run(cfg.run.tracking_uri, cfg.run_name, cfg.run.experiment, asdict(cfg),
             DESCRIPTION.format(d=cfg.model.latent_dim), tags=["beta-vae"]) as run:
        run.add_model("beta-vae", net)
        if perceptual is not None:
            run.add_model("vgg16", perceptual, source="torchvision, ImageNet", role="perceptual distance, frozen")
        since = time.perf_counter()
        for epoch in range(cfg.train.epochs):
            for x, _ in loader:
                x = x.contiguous(memory_format=torch.channels_last)
                beta = beta_at(step / len(loader), cfg.train.epochs, cfg.loss.beta, cfg.loss.warmup)
                loss, terms = loss_terms(net, x, cfg.loss, perceptual, beta, cfg.run.bfloat16)
                opt.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.train.grad_clip)
                opt.step()
                clipped += norm.item() > cfg.train.grad_clip
                if step % cfg.train.log_every == 0 or step == steps - 1:
                    terms.pop("kl_per_dimension")
                    run.log({"train/loss": loss.item(), "train/beta": beta, "train/lr": schedule.get_last_lr()[0],
                             "train/grad_norm": norm.item(), "train/clipped_share": clipped / (step + 1)}
                            | {f"train/{name}": value.item() for name, value in terms.items()}, step, steps)
                schedule.step()
                step += 1
            if (epoch + 1) % cfg.train.eval_every == 0 or epoch == cfg.train.epochs - 1:
                scores = validate(net, held_out, cfg.loss, perceptual, cfg.run.bfloat16)
                run.log({f"val/{name}": value for name, value in scores.items()}, step - 1)
                run.log_image("morph", pairs_sheet(net, photos, held_out), step - 1)
                print(f"{cfg.run_name} epoch {epoch + 1}: " + " ".join(f"{k} {v:.4g}" for k, v in scores.items())
                      + f" ({(time.perf_counter() - since) / (epoch + 1):.1f} s per epoch)", flush=True)
                if not math.isfinite(scores["loss"]):
                    raise RuntimeError(f"the loss is {scores['loss']} after epoch {epoch + 1}: lower train.lr")
                if scores["loss"] < best:
                    best = scores["loss"]
                    torch.save({"config": asdict(cfg), "epoch": epoch + 1, "val": scores, "state": net.state_dict()},
                               path)
        kept = torch.load(path, weights_only=True)
        alive = kept["val"]["used_dimensions"] > 0
        run.set_gate("no posterior collapse", "pass" if alive else "fail", kept["val"]["used_dimensions"],
                     f"1 dimension or more above {USED_NATS} nats")
        run.event(f"Kept epoch {kept['epoch']}: {kept['val']}")
        if not alive:
            print("The posterior has collapsed: every picture comes out the same. Lower loss.beta.", flush=True)
    return path


def load_checkpoint(path: str | Path) -> tuple[BetaVAE, Config]:
    """The network of a checkpoint written by `train`, in eval mode, and the settings it was trained with."""
    kept = torch.load(path, weights_only=True)
    cfg = Config()
    for section, values in kept["config"].items():
        for name, value in values.items():
            setattr(getattr(cfg, section), name, value)
    net = build_model(cfg)
    net.load_state_dict(kept["state"])
    return net.eval().requires_grad_(False), cfg
