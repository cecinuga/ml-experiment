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
import signal
import threading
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
from .device import pick_device, pick_precision
from .evaluate import busy_photos, inference_copy, preview, score, summary
from .losses import LossWeights, segmentation_loss
from .model import Segmenter, count_parameters
from .synthetic import toy_streets
from .tracking import Tracker, peak_memory_gb


def make_optimizer(model: Segmenter, lr: float, weight_decay: float, body_lr: float = 1.) -> torch.optim.AdamW:
    """AdamW; only convolution weights decay, not the biases nor the batch norms' scales. body_lr: rate of everything
    but the last class layers, as a share of `lr`.

    Adam moves every weight by about the learning rate per step, however small its gradient is. A rate that lets the
    outputs of new classes grow in a few hundred steps shakes the weights that came with a checkpoint apart: with one
    rate of 3e-4 for all, the mask AP of the published weights fell from 0.167 to 0.12 in 240 steps."""
    last = {id(p) for branch in model.cls for p in branch[-1].parameters()}
    groups = []
    for scale, mine in ((1., True), (body_lr, False)):
        for decay, kernel in ((weight_decay, True), (0., False)):
            chosen = [p for p in model.parameters() if (id(p) in last) == mine and (p.ndim > 1) == kernel]
            groups.append(dict(params=chosen, weight_decay=decay, scale=scale))
    return torch.optim.AdamW(groups, lr=lr, fused=True)


class Average:
    """Exponential moving average of weights and batch-norm statistics: the model that is evaluated and kept.
    It reaches back over the last ninth of the steps done so far, whatever the length of the run, until `decay` caps it."""

    def __init__(self, model: Segmenter, decay: float):
        self.model, self.decay = copy.deepcopy(model).eval().requires_grad_(False), decay
        self._pairs = [[a for a in m.state_dict().values() if a.is_floating_point()] for m in (self.model, model)]

    @torch.no_grad()
    def update(self, step: int) -> None:
        torch._foreach_lerp_(*self._pairs, 1 - min(self.decay, (1 + step) / (10 + step)))


class Step:
    """One optimizer step. keep_norms: every batch norm goes on using the statistics it came with instead of measuring
    each batch. `freeze_backbone` runs the backbone without a graph and leaves it untouched."""

    def __init__(self, model: Segmenter, optimizer: torch.optim.Optimizer, weights: LossWeights, device: torch.device,
                 dtype: torch.dtype | None, clip: float, keep_norms: bool = False):
        self.model, self.optimizer, self.weights, self.device, self.dtype, self.clip = model, optimizer, weights, device, dtype, clip
        self.keep_norms = keep_norms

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
        self.model.train(not self.keep_norms)       # batch norm is the only layer that behaves differently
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
            group["lr"] = lr * group["scale"]
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return logs | {"grad_norm": norm}


class FinishStep:
    """While active, Ctrl-C (or a polite `kill`) only sets `asked`: the step under way ends first, so that what is
    saved is the exact state after a whole number of steps. A second Ctrl-C stops at once."""

    def __enter__(self) -> "FinishStep":
        self.asked = False
        self._before = {s: signal.signal(s, self._ask) for s in (signal.SIGINT, signal.SIGTERM)} if threading.current_thread() is threading.main_thread() else {}
        return self

    def _ask(self, *_) -> None:
        if self.asked:
            raise KeyboardInterrupt
        self.asked = True

    def __exit__(self, *_) -> None:
        for number, handler in self._before.items():
            signal.signal(number, handler)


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
    dtype = pick_precision(t.precision, model, device, (8, 3, 320, 320), training=True)
    optimizer, average = make_optimizer(model, t.lr, t.weight_decay, t.body_lr), Average(model, t.ema)
    start, best, run_id = 0, -1., None
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"]), average.model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"]), torch.set_rng_state(state["rng"])
        start, best, run_id = state["step"], state["best"], state["run_id"]
    step_fn = Step(model, optimizer, cfg.loss, device, dtype, t.grad_clip, t.keep_norms)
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

        def evaluate(step: int) -> dict[str, float]:
            nonlocal best
            result = score(average.model, val, cfg.eval.size, cfg.eval.batch, cfg.eval.confidence, device, dtype)
            scores = summary(result, val.names)
            tracker.metrics(step, {f"val/{k}": v for k, v in scores.items()})
            tracker.image("val_labels_above_model_below", preview(average.model, val, shown, cfg.eval.size, device, dtype), step)
            tracker.flush()
            print(f"step {step}/{t.steps}  mask AP {scores['ap']:.3f}  AP50 {scores['ap50']:.3f}", flush=True)
            if scores["ap"] > best:
                best = scores["ap"]
                save("best.pt", step, start_scores=result.start_scores().tolist())
            return scores

        batches = train_loader(data, start * t.accumulate, workers, pin=device.type == "cuda")
        scores = evaluate(0) if note else {}        # what the starting weights already know: the number to beat
        window, waited, began = [], 0., time.perf_counter()
        with FinishStep() as stop:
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
                    scores = evaluate(done)
                if done % t.ckpt_every == 0 or done == t.steps:
                    save_last(done)
                if done % t.log_every == 0 or done % t.eval_every == 0:
                    window, waited, began = [], 0., time.perf_counter()         # evaluation is not training time
                if stop.asked:
                    save_last(done)
                    print(f"stopped after step {done}; continue with --resume {folder / 'last.pt'}", flush=True)
                    raise KeyboardInterrupt
        tracker.file(folder / "best.pt", "checkpoints")
        if cfg.track.log_model:
            state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            final = Segmenter(**state["args"])
            final.load_state_dict(state["weights"])
            tracker.model(inference_copy(final), cfg.eval.size, pack.names)
    return scores
