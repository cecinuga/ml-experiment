"""Train the segmenter, tracked in MLflow.

Where the time and the memory of a step go, and what is done about it (each one measured by
`scripts/benchmark_training.py`, numbers in the README):

- the arithmetic: channels-last layout, bfloat16 where the machine runs it faster, small images first;
- the graph that backward needs: masks compared at sampled points, no graph at all for a frozen backbone,
  gradients accumulated over small batches;
- the allocator: freed activations are kept for the next step instead of being returned to the system;
- everything around the step: packed photos, batches written once, metrics sent in bulk.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from stwm_utils.config import load_config
from stwm_utils.training import cosine_lr, keep_freed_memory, save_ckpt

from .checkpoint import load_weights
from .classes import STREET_NAMES
from .config import Config
from .data import Pack, SizeSchedule, TrainBatches, train_loader
from .evaluate import busy_photos, inference_copy, mask_ap, preview
from .losses import LossWeights, segmentation_loss
from .model import Segmenter, count_parameters
from .synthetic import toy_streets
from .tracking import Tracker, peak_memory_gb


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def pick_precision(name: str, model: Segmenter, device: torch.device) -> torch.dtype | None:
    """The autocast type, or None for plain float32. "auto" times three forward and backward passes with
    each, on images large enough to show the difference: bfloat16 was 1.6 times as fast on a CPU with AMX, and is
    only emulated on one that lacks the instructions. Takes about 3 seconds."""
    if name not in ("auto", "bf16", "fp32"):
        raise ValueError(f"train.precision is {name!r}, expected auto, bf16 or fp32")
    if name != "auto":
        return torch.bfloat16 if name == "bf16" else None
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else None
    if device.type != "cpu":
        return None
    probe, x = copy.deepcopy(model).train(), torch.rand(8, 3, 320, 320).contiguous(memory_format=torch.channels_last)
    best = {}
    for _ in range(4):                          # the first round warms the allocator and the kernels up
        for dtype in (None, torch.bfloat16):
            start = time.perf_counter()
            with torch.autocast("cpu", torch.bfloat16, enabled=dtype is not None):
                raw = probe(x)
            (raw.scores.float().mean() + raw.boxes.float().mean() + raw.coefs.float().mean() + raw.protos.float().mean()).backward()
            best[dtype] = min(best.get(dtype, math.inf), time.perf_counter() - start)
    return torch.bfloat16 if best[torch.bfloat16] < .95 * best[None] else None


def make_optimizer(model: Segmenter, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW; only convolution weights decay, not the biases nor the batch norms' scales."""
    kernels = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.AdamW([dict(params=kernels, weight_decay=weight_decay), dict(params=rest, weight_decay=0.)], lr=lr, fused=True)


class Average:
    """Exponential moving average of weights and batch-norm statistics: the model that is evaluated and kept.
    The decay rises from 0 to its final value over the first updates, so the random start is soon forgotten."""

    def __init__(self, model: Segmenter, decay: float):
        self.model, self.decay = copy.deepcopy(model).eval().requires_grad_(False), decay
        self._pairs = [[a for a in m.state_dict().values() if a.is_floating_point()] for m in (self.model, model)]

    @torch.no_grad()
    def update(self, step: int) -> None:
        torch._foreach_lerp_(*self._pairs, 1 - self.decay * (1 - math.exp(-(step + 1) / 2000)))


class Step:
    """One optimizer step. `freeze_backbone` runs the backbone without a graph and leaves it untouched."""

    def __init__(self, model: Segmenter, optimizer: torch.optim.Optimizer, weights: LossWeights, device: torch.device,
                 dtype: torch.dtype | None, clip: float):
        self.model, self.optimizer, self.weights, self.device, self.dtype, self.clip = model, optimizer, weights, device, dtype, clip

    def forward(self, images: torch.Tensor, freeze_backbone: bool):
        images = images.float().div_(255)           # batches arrive channels-last and stay so
        with torch.autocast(self.device.type, self.dtype, enabled=self.dtype is not None):
            if not freeze_backbone:
                return self.model(images)
            with torch.no_grad():
                maps = self.model.backbone(images)
            return self.model.head(self.model.neck(*maps))

    def __call__(self, batches: list, lr: float, freeze_backbone: bool = False) -> dict[str, float]:
        """batches: what to accumulate. Returns the weighted losses, their sum and the gradient norm."""
        self.model.train()
        if freeze_backbone:                         # its batch norms must keep the statistics they came with
            for name in Segmenter.BACKBONE:
                getattr(self.model, name).eval()
        logs: dict[str, float] = {}
        for batch in batches:
            batch = batch.to(self.device)
            raw = self.forward(batch.images, freeze_backbone)
            loss, parts = segmentation_loss(self.model, raw, batch, self.weights)
            (loss / len(batches)).backward()
            for name, value in {"loss": loss, **parts}.items():
                logs[name] = logs.get(name, 0.) + value.item() / len(batches)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip).item()
        if not math.isfinite(norm):
            raise FloatingPointError(f"the gradient is {norm} (losses {logs}): lower train.lr or set train.precision=fp32")
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return logs | {"grad_norm": norm}


def open_packs(cfg: Config) -> tuple[Pack, Pack]:
    if cfg.data.synthetic:
        return toy_streets(Path("cache/toy/train"), 64, seed=1), toy_streets(Path("cache/toy/val"), 16, seed=2)
    packs = Pack(cfg.data.train, cfg.data.train_limit), Pack(cfg.data.val, cfg.data.val_limit)
    for pack in packs:
        if pack.names != STREET_NAMES:
            raise SystemExit(f"{pack.path.parent} was packed for other classes than worldswap/classes.py lists: "
                             f"run scripts/get_street_data.py again")
    return packs


def resumed_config(checkpoint: Path, overrides: list[str]) -> Config:
    """The config stored in a checkpoint, with `overrides` ("section.key=value") on top."""
    if not checkpoint.exists():
        raise SystemExit(f"No checkpoint at {checkpoint}")
    flat = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    return load_config(None, [f"{k}={v!r}" for k, v in flat.items()] + overrides, Config)


def train(cfg: Config, resume: Path | None = None) -> dict[str, float]:
    """Run or resume a training. Writes last.pt and best.pt to run.ckpt_dir; returns the last validation scores."""
    keep_freed_memory()
    if cfg.run.threads:
        torch.set_num_threads(cfg.run.threads)
    torch.manual_seed(cfg.run.seed)
    cv2.setNumThreads(1)                            # batches are shared out by whole images instead
    t, device = cfg.train, pick_device(cfg.run.device)
    workers = cfg.data.workers if cfg.data.workers >= 0 else 2 * (device.type == "cuda")
    pack, val = open_packs(cfg)
    sizes = SizeSchedule(t.sizes, t.shares, t.steps * t.accumulate)
    data = TrainBatches(pack, t.batch, sizes, cfg.augment, cfg.run.seed, cfg.data.rare,
                        plain_from=round((1 - t.plain_tail) * t.steps * t.accumulate), threads=1 if workers else torch.get_num_threads())

    model = Segmenter(len(pack.names), cfg.model.width, cfg.model.class_width)
    note = load_weights(model, cfg.model.init, pack.names) if cfg.model.init and not resume else ""
    model = model.to(device, memory_format=torch.channels_last)
    dtype = pick_precision(t.precision, model, device)
    optimizer, average = make_optimizer(model, t.lr, t.weight_decay), Average(model, t.ema)
    start, best, run_id = 0, -1., None
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"]), average.model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"]), torch.set_rng_state(state["rng"])
        start, best, run_id = state["step"], state["best"], state["run_id"]
    step_fn = Step(model, optimizer, cfg.loss, device, dtype, t.grad_clip)
    folder, frozen_until = Path(cfg.run.ckpt_dir), round(t.freeze * t.steps)
    shown = busy_photos(val, cfg.eval.preview)

    with Tracker(cfg.track, cfg.run.name, cfg.flat(), run_id) as tracker:
        tracker.tags(weights=count_parameters(model), device=device.type, precision="bf16" if dtype else "fp32",
                     photos=f"{len(pack)} train, {len(val)} val", start=note or "random weights")
        print(f"{count_parameters(model):,} weights, {len(pack)} photos, {device.type}, {'bf16' if dtype else 'fp32'}, "
              f"steps {start} to {t.steps}. MLflow run {tracker.id}")

        def save(name: str, step: int, **extra) -> Path:
            save_ckpt(folder / name, dict(weights=average.model.state_dict(), args=model.args, names=list(pack.names),
                                          step=step, best=best, run_id=tracker.id, config=cfg.flat(), **extra))
            return folder / name

        def save_last(step: int) -> None:
            save("last.pt", step, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state())

        batches = train_loader(data, start * t.accumulate, workers, pin=device.type == "cuda")
        scores: dict[str, float] = {}
        window, waited, began = [], 0., time.perf_counter()
        step = start
        try:
            for step in range(start, t.steps):
                asked = time.perf_counter()
                group = [next(batches) for _ in range(t.accumulate)]
                waited += time.perf_counter() - asked
                lr = t.lr * cosine_lr(step, t.warmup, t.steps)
                window.append(step_fn(group, lr, freeze_backbone=step < frozen_until))
                average.update(step)
                done = step + 1
                if done % t.log_every == 0:
                    spent = time.perf_counter() - began
                    logs = {f"train/{k}": float(np.mean([w[k] for w in window])) for k in window[0]}
                    logs |= {"train/lr": lr, "train/image_side": sizes(step * t.accumulate),
                             "speed/images_per_s": len(window) * t.batch * t.accumulate / spent,
                             "speed/waiting_for_data": waited / spent, "speed/peak_ram_gb": peak_memory_gb()}
                    if device.type == "cuda":
                        logs["speed/peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                    tracker.metrics(done, logs)
                    print(f"step {done}/{t.steps}  loss {logs['train/loss']:.3f}  {logs['speed/images_per_s']:.1f} images/s", flush=True)
                if done % t.eval_every == 0 or done == t.steps:
                    scores = mask_ap(average.model, val, cfg.eval.size, cfg.eval.batch, cfg.eval.confidence, device, dtype)
                    tracker.metrics(done, {f"val/{k}": v for k, v in scores.items()})
                    tracker.image("val_labels_above_model_below", preview(average.model, val, shown, cfg.eval.size, device, dtype), done)
                    tracker.flush()
                    print(f"step {done}/{t.steps}  mask AP {scores['ap']:.3f}  AP50 {scores['ap50']:.3f}", flush=True)
                    if scores["ap"] > best:
                        best = scores["ap"]
                        save("best.pt", done)
                if done % t.ckpt_every == 0 or done == t.steps:
                    save_last(done)
                if done % t.log_every == 0 or done % t.eval_every == 0:
                    window, waited, began = [], 0., time.perf_counter()         # evaluation is not training time
        except KeyboardInterrupt:
            save_last(step)
            print(f"stopped at step {step}; continue with --resume {folder / 'last.pt'}")
            raise
        tracker.file(folder / "best.pt", "checkpoints")
        if cfg.track.log_model:
            state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            final = Segmenter(**state["args"])
            final.load_state_dict(state["weights"])
            tracker.model(inference_copy(final), cfg.eval.size, pack.names)
    return scores
