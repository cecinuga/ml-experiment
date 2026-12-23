"""Run the segmenter on the frames of a video."""

from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from .checkpoint import load_segmenter, read_published
from .classes import COCO
from .device import pick_device, pick_precision
from .evaluate import inference_copy
from .model import STRIDES, Segmenter, load_published
from .postprocess import Instance, detect, to_instances


def load_any(path: Path) -> tuple[Segmenter, tuple[str, ...]]:
    """One of our checkpoints, or a published yolov8n-seg.pt with its 80 COCO classes."""
    try:
        return load_segmenter(path)
    except pickle.UnpicklingError:
        model = Segmenter(len(COCO))
        load_published(model, read_published(path), {i: i for i in range(len(COCO))})
        return model, COCO


class VideoSegmenter:
    """size: long side of the picture the network sees, px. confidence: least score; keep it low, the tracker decides
    with the scores of several frames, and with a threshold per class."""

    def __init__(self, weights: Path, size: int = 640, confidence: float = .06, device: str = "auto"):
        model, self.names = load_any(weights)
        self.device, self.size, self.confidence = pick_device(device), size, confidence
        self.model = inference_copy(model).to(self.device, memory_format=torch.channels_last)
        self.dtype = pick_precision("auto", self.model, self.device, (1, 3, _round_up(size * 9 // 16), _round_up(size)), training=False)

    @torch.inference_mode()
    def __call__(self, frame: np.ndarray) -> list[Instance]:
        """frame: (H, W, 3) uint8 BGR."""
        height, width = frame.shape[:2]
        scale = min(1., self.size / max(height, width))
        h, w = round(height * scale), round(width * scale)
        canvas = np.full((_round_up(h), _round_up(w), 3), 114, np.uint8)
        canvas[:h, :w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)[..., ::-1]
        x = torch.from_numpy(canvas)[None].permute(0, 3, 1, 2).to(self.device).float() / 255
        with torch.autocast(self.device.type, self.dtype, enabled=self.dtype is not None):
            raw = self.model(x)
        return to_instances(detect(self.model, raw, self.confidence)[0], self.names, scale, (height, width))


def _round_up(pixels: int) -> int:
    return -(-pixels // STRIDES[-1]) * STRIDES[-1]
