"""Put a sprite under the light of the scene. No learned weights.

Light multiplies linear colour, so in log space a change of light is a shift and a change of contrast is a
scale. Both are measured on the two scenes, never on the object:

    log o' = mean_B + s * (log o - mean_A),    s = spread_B / spread_A

A is the photo the sprite came from, B the current frame. The usual recipe, matching the object's colours to
those of the background, would paint a green tree asphalt grey; matching scene to scene moves the light and
leaves the identity alone. Per channel this is a table of 256 entries.
"""

from __future__ import annotations

import cv2
import numpy as np

_LOG_LINEAR = np.log((np.arange(256) / 255.) ** 2.2 + 2e-3).astype(np.float32)


def scene_light(image: np.ndarray) -> np.ndarray:
    """(6,) mean and spread per channel of a uint8 BGR image, in log-linear space, on a thumbnail without outliers."""
    v = _LOG_LINEAR[cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA).reshape(-1, 3)]
    v = np.clip(v, *np.percentile(v, (3, 97), axis=0))
    return np.concatenate([v.mean(0), v.std(0) + .05])


def light_table(source: np.ndarray, target: np.ndarray, level: float = .4, colour: float = .3, contrast: float = .15) -> np.ndarray:
    """(256, 1, 3) uint8 table that moves colours from the light `source` to the light `target`.

    The three factors say how much of the difference between two scenes is believed to be light rather than content
    (a forest IS greener than a car park). Fitted on 700 pairs of photos, checked on 800 others.
    """
    shift = target[:3] - source[:3]
    brightness = shift.mean()
    shift = level * np.clip(brightness, -1.6, 1.6) + colour * np.clip(shift - brightness, -.5, .5)
    s = np.clip(target[3:] / source[3:], .5, 1.6).mean() ** contrast
    y = (_LOG_LINEAR[:, None] - source[:3]) * s + source[:3] + shift
    y = np.clip(np.exp(y) - 2e-3, 0, 1) ** (1 / 2.2) * 255
    return np.round(y).astype(np.uint8).reshape(256, 1, 3)
