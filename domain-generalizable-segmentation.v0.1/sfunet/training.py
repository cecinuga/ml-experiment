"""The training run: the same scenes for every model, its curves in MLflow, and its score in every domain.

* Every model gets the same scenes, styles and flips, step by step: they come from their own random
  generators, so what a model draws for itself (DSU, skip dropout) cannot shift them.
* The unseen domains are scored once, when training is over, and never used to choose anything. While it
  runs, the only score is on held-out images of the training domain, where the centre threshold is chosen too.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path

import mlflow
import numpy as np
import torch

from stwm_utils.scripting import grid_image

from .augment import paste_unknown, style_view
from .config import Config, ModelCfg
from .instances import Instances, group_instances, instance_targets, unflip
from .losses import consistency_terms, supervised_terms
from .metrics import panoptic_quality
from .model import SFInstUNet
from .scenes import DOMAINS, N_CLASSES, SOURCE, UNSEEN, draw_batch
from .tracking import recorded_run

UNKNOWN_CLASS = N_CLASSES                   # the extra class of pasted unknown objects
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)      # centre thresholds tried on held-out images
VAL_SEED, FINAL_SEED = 555, 1234            # scenes of the held-out set and of the final scores; training uses run.seed
EVAL_BATCH = 32
PREVIEW_IMAGES, PREVIEW_ZOOM = 6, 3

Scores = dict[float, tuple[float, float]]   # centre threshold -> (class-aware PQ, class-agnostic PQ)


def build_model(cfg: ModelCfg, n_classes: int) -> SFInstUNet:
    """SF-InstUNet, or the plain U-Net with the same heads, with random weights from torch's global generator."""
    sf = cfg.kind == "sf"
    return SFInstUNet(n_classes, tuple(cfg.widths), dg=sf, geo_tap="half" if sf else "full",
                      p_skip_drop=cfg.skip_drop, aspp=cfg.aspp)


def load_checkpoint(path: str | Path) -> tuple[SFInstUNet, float]:
    """The network of a checkpoint written by train(), in eval mode, and its threshold for group_instances."""
    ckpt = torch.load(path, weights_only=True)
    net = build_model(ModelCfg(**ckpt["model"]), ckpt["n_classes"])
    net.load_state_dict(ckpt["state"])
    return net.eval(), ckpt["threshold"]


def training_views(cfg: Config) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]]:
    """One item per step: images (2 * batch, 3, H, W), sem and inst (batch, H, W), and whether view b is mirrored.

    The images are view a of every scene, then view b. Mirrored or not, sem and inst are in view a's frame.
    """
    rng = np.random.default_rng(cfg.run.seed)
    for step in range(cfg.train.steps):
        x, sem, inst = draw_batch(SOURCE, cfg.data.batch, rng)
        with torch.random.fork_rng():
            torch.manual_seed(1_000_003 * (cfg.run.seed + 1) + step)    # so far apart that no two runs share styles
            if cfg.data.unknown:
                x, sem, inst = paste_unknown(x, sem, inst, UNKNOWN_CLASS)
            if cfg.data.style_aug:
                a, b = (style_view(x, sem, inst, N_CLASSES + cfg.data.unknown) for _ in range(2))
            else:
                a, b = x, x
            mirrored = torch.rand(1).item() < 0.5
        yield torch.cat([a, b.flip(-1) if mirrored else b]), sem, inst, mirrored


def training_loss(net: SFInstUNet, views: tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool], cfg: Config,
                  ramp: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The loss of one step, and its terms by name (unweighted).

    Both views learn from the labels. SF-InstUNet also learns to answer the same for both, with a weight
    that grows with `ramp` (0 to 1): early on the two answers are noise, and agreeing on noise teaches nothing.
    """
    x, sem, inst, mirrored = views
    out = net(x)
    n = len(sem)
    a, b = {k: v[:n] for k, v in out.items()}, {k: v[n:] for k, v in out.items()}
    if mirrored:
        b = unflip(b)
    targets = instance_targets(inst.numpy())
    terms_a, terms_b = supervised_terms(a, sem, targets), supervised_terms(b, sem, targets)
    loss = sum(terms_a.values()) + sum(terms_b.values())
    terms = {f"labels_{k}": terms_a[k] + terms_b[k] for k in terms_a}
    if cfg.model.kind == "sf":
        agree = consistency_terms(a, b)
        loss = loss + ramp * sum(getattr(cfg.train, f"w_{k}") * v for k, v in agree.items())
        terms |= {f"agree_{k}": v for k, v in agree.items()}
    return loss, terms


@torch.inference_mode()
def predict(net: SFInstUNet, x: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    """The network's outputs for images x (N, 3, H, W), in batches of EVAL_BATCH, in eval mode."""
    net.eval()
    return [net(part) for part in x.split(EVAL_BATCH)]


def find_objects(outs: list[dict[str, torch.Tensor]], threshold: float) -> list[Instances]:
    """Objects of every image. Every object is named: the scores count a class for each (unknown_conf = 0)."""
    return [r for out in outs for r in group_instances(out, threshold, unknown_conf=0.0, unknown_class=UNKNOWN_CLASS)]


def score_domain(net: SFInstUNet, domain: str, n: int, seed: int) -> tuple[Scores, np.ndarray]:
    """PQ on n scenes of a domain for every centre threshold, and a picture of the first few (RGB uint8).

    The picture's rows: the images, the true objects, the objects found (one colour per object).
    """
    x, sem, inst = draw_batch(domain, n, np.random.default_rng(seed))
    outs = predict(net, x)
    found = {t: find_objects(outs, t) for t in THRESHOLDS}
    scores = {t: panoptic_quality(f, sem.numpy(), inst.numpy(), N_CLASSES) for t, f in found.items()}
    shown = found[best_threshold(scores)][:PREVIEW_IMAGES]
    images = (x[:PREVIEW_IMAGES].permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    rows = [images, [colour_objects(i) for i in inst[:PREVIEW_IMAGES].numpy()], [colour_objects(i) for i, _ in shown]]
    return scores, grid_image([[im.repeat(PREVIEW_ZOOM, 0).repeat(PREVIEW_ZOOM, 1) for im in row] for row in rows])


def best_threshold(scores: Scores) -> float:
    """The threshold with the highest class-aware PQ; the lowest of them on a tie."""
    return max(scores, key=lambda t: scores[t][0])


def colour_objects(inst: np.ndarray) -> np.ndarray:
    """An instance map (H, W) as RGB uint8: black background, a fixed colour per id."""
    palette = np.random.default_rng(0).integers(70, 256, (inst.max() + 1, 3), dtype=np.uint8)
    palette[0] = 0
    return palette[inst]


def train(cfg: Config) -> Path:
    """Train one model, record the run in MLflow, score every domain. Returns the checkpoint's path.

    The checkpoint (weights, model config, centre threshold) and results.json (every score at every
    threshold) are attached to the run.
    """
    torch.set_num_threads(cfg.run.threads or os.cpu_count())
    torch.manual_seed(cfg.run.seed)
    n_classes = N_CLASSES + cfg.data.unknown
    net = build_model(cfg.model, n_classes)
    with recorded_run(cfg, net) as run:
        _optimise(net, cfg)
        results, threshold = _final_scores(net, cfg)
        path = Path(cfg.run.ckpt_dir) / f"{cfg.run_name}-{run.info.run_id[:8]}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": vars(cfg.model), "n_classes": n_classes, "threshold": threshold,
                    "state": net.state_dict()}, path)
        mlflow.log_artifact(str(path), "checkpoint")
        mlflow.log_dict(results, "results.json")
    return path


def _optimise(net: SFInstUNet, cfg: Config) -> None:
    """The training loop, with its curves (train/...) and the held-out score (val/...) in the active run."""
    steps = cfg.train.steps
    opt = torch.optim.AdamW(net.parameters(), cfg.train.lr, weight_decay=cfg.train.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.train.lr, total_steps=steps)
    net.train()
    since, images = time.perf_counter(), 0
    for step, views in enumerate(training_views(cfg)):
        ramp = min(1.0, step / (cfg.train.ramp * steps)) if cfg.train.ramp else 1.0
        loss, terms = training_loss(net, views, cfg, ramp)
        opt.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.train.grad_clip)
        lr = schedule.get_last_lr()[0]
        opt.step()
        schedule.step()
        images += len(views[0])
        if step % cfg.mlflow.log_every == 0 or step == steps - 1:
            seconds = time.perf_counter() - since
            mlflow.log_metrics({"train/loss": loss.item(), "train/grad_norm": grad_norm.item(), "train/lr": lr,
                                "train/ramp": ramp, "train/images_per_s": images / seconds}
                               | {f"train/{k}": v.item() for k, v in terms.items()}, step=step)
            since, images = time.perf_counter(), 0
        if step and step % cfg.eval.every == 0:
            _log_val(net, cfg, step)
            net.train()
            since, images = time.perf_counter(), 0


def _log_val(net: SFInstUNet, cfg: Config, step: int) -> tuple[Scores, float]:
    """Score the held-out images of the training domain. Returns the scores and the centre threshold they pick."""
    scores, picture = score_domain(net, SOURCE, cfg.eval.images, VAL_SEED)
    threshold = best_threshold(scores)
    aware, agnostic = scores[threshold]
    mlflow.log_metrics({"val/pq_aware": aware, "val/pq_agnostic": agnostic, "val/threshold": threshold}, step=step)
    mlflow.log_image(picture, key="val", step=step)
    print(f"step {step}: held-out PQ {aware:.3f} class-aware, {agnostic:.3f} class-agnostic", flush=True)
    return scores, threshold


def _final_scores(net: SFInstUNet, cfg: Config) -> tuple[dict, float]:
    """Score every domain at the threshold chosen on held-out images. Returns (results.json's content, threshold)."""
    val, threshold = _log_val(net, cfg, cfg.train.steps)
    grid = {"val": val}
    for domain in DOMAINS:
        grid[domain], picture = score_domain(net, domain, cfg.eval.images, FINAL_SEED)
        aware, agnostic = grid[domain][threshold]
        mlflow.log_metrics({f"final/{domain}/pq_aware": aware, f"final/{domain}/pq_agnostic": agnostic})
        mlflow.log_image(picture, key=f"final_{domain}", step=cfg.train.steps)
        print(f"{domain:10s} PQ {aware:.3f} class-aware, {agnostic:.3f} class-agnostic", flush=True)
    mean = np.mean([grid[d][threshold] for d in UNSEEN], axis=0)
    mlflow.log_metrics({"final/unseen_mean/pq_aware": mean[0], "final/unseen_mean/pq_agnostic": mean[1]})
    print(f"{'unseen':10s} PQ {mean[0]:.3f} class-aware, {mean[1]:.3f} class-agnostic (mean of {', '.join(UNSEEN)})")
    return {"threshold": threshold, "pq_by_threshold": grid}, threshold
