"""Where to compute, and in which number format."""

from __future__ import annotations

import copy
import math
import time

import torch

from .model import Segmenter


def pick_device(name: str) -> torch.device:
    """"auto" = a CUDA GPU if there is one, else the CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def pick_precision(name: str, model: Segmenter, device: torch.device, shape: tuple[int, int, int, int], training: bool) -> torch.dtype | None:
    """The autocast type, or None for plain float32. "auto" times both on a CPU, on random images of `shape` (large
    enough to show the difference), with the backward pass if `training`. bfloat16 was 1.6 times as fast to train on a
    CPU with AMX, and is only emulated on one that lacks the instructions."""
    if name not in ("auto", "bf16", "fp32"):
        raise ValueError(f"precision is {name!r}, expected auto, bf16 or fp32")
    if name != "auto":
        return torch.bfloat16 if name == "bf16" else None
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else None
    if device.type != "cpu":
        return None
    probe = copy.deepcopy(model).train(training)            # a copy: the batch norms and gradients of `model` stay as they are
    x, best = torch.rand(shape).contiguous(memory_format=torch.channels_last), {None: math.inf, torch.bfloat16: math.inf}
    for _ in range(4):                                      # the first round warms the allocator and the kernels up
        for dtype in best:
            start = time.perf_counter()
            with torch.set_grad_enabled(training), torch.autocast("cpu", torch.bfloat16, enabled=dtype is not None):
                raw = probe(x)
            if training:
                sum(v.float().mean() for v in (raw.boxes, raw.scores, raw.coefs, raw.protos)).backward()
            best[dtype] = min(best[dtype], time.perf_counter() - start)
    return torch.bfloat16 if best[torch.bfloat16] < .95 * best[None] else None
