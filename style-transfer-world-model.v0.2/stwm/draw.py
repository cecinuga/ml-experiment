"""Pictures of the entities: each entity in its own colour over the frame, for contact sheets and the dashboard."""

from __future__ import annotations

import numpy as np

# 12 distinct colours (RGB), then repeated
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [170, 110, 40]],
                   np.uint8)


def overlay(frame: np.ndarray, labels: np.ndarray, stride: int, strength: float = 0.5) -> np.ndarray:
    """RGB uint8 frame (H, W, 3) with each entity of labels (h, w) tinted in its colour and outlined in white."""
    full = np.repeat(np.repeat(labels, stride, 0), stride, 1)
    H, W = frame.shape[:2]
    full = np.pad(full, ((0, max(0, H - full.shape[0])), (0, max(0, W - full.shape[1]))), mode="edge")[:H, :W]
    tint = PALETTE[full % len(PALETTE)].astype(np.float32)
    out = (1 - strength) * frame.astype(np.float32) + strength * tint
    edge = np.zeros((H, W), bool)
    edge[:, 1:] |= full[:, 1:] != full[:, :-1]
    edge[1:, :] |= full[1:, :] != full[:-1, :]
    out[edge] = 255
    return out.astype(np.uint8)
