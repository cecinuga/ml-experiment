"""Pictures in and out: a photo to the square the network reads, and a morph to a strip or an animation.

Files are RGB on disk and in every function here. Inside the network a picture is (3, S, S) float32 in [-1, 1], the
range of the decoder's tanh.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torchvision.transforms.v2.functional import resize


def read_photo(path: str | Path) -> np.ndarray:
    """(H, W, 3) uint8 RGB. Raises ValueError when the file is missing or no picture."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{path} is not a picture that OpenCV can read")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def square(image: np.ndarray, box: tuple[float, float, float, float] | None = None, margin: float = 1.0) -> np.ndarray:
    """The square of a photo that holds `box` (left, top, right, bottom, in pixels), a view of its pixels.

    Its side is `margin` times the box's longer side. Where it would leave the photo it is moved, or made smaller, so
    no pixel is invented. Without a box: the largest square in the middle.
    """
    h, w = image.shape[:2]
    left, top, right, bottom = box or (0, 0, w, h)
    side = max(1, int(min(max(right - left, bottom - top) * margin, h, w)))
    x = round(min(max((left + right - side) / 2, 0), w - side))
    y = round(min(max((top + bottom - side) / 2, 0), h - side))
    return image[y:y + side, x:x + side]


def to_tensor(image: np.ndarray, size: int) -> Tensor:
    """A square (H, H, 3) uint8 picture -> (3, size, size) float32 in [-1, 1], with the filter of the training crops."""
    x = torch.from_numpy(image.copy()).permute(2, 0, 1).float()
    return resize(x, [size, size], antialias=True) / 127.5 - 1


def to_uint8(x: Tensor) -> np.ndarray:
    """(..., 3, H, W) in [-1, 1] -> (..., H, W, 3) uint8."""
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().movedim(-3, -1).numpy()


def enlarge(image: np.ndarray, zoom: int) -> np.ndarray:
    """Every pixel becomes `zoom` x `zoom` smooth ones: at their true size the pictures are too small to look at."""
    return cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)


def write_picture(path: Path, image: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 RGB picture in the format of the file's ending, making the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {path}")


def write_gif(path: Path, frames: list[np.ndarray], seconds: float) -> None:
    """An endless animation of `seconds` that plays the frames forward and then backward, resting at both ends."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    there_and_back = [Image.fromarray(f) for f in frames + frames[-2:0:-1]]
    step_ms = max(20, round(1000 * seconds / len(there_and_back)))          # browsers slow down anything below 20 ms
    durations = [step_ms] * len(there_and_back)
    durations[0] = durations[len(frames) - 1] = step_ms + 500
    there_and_back[0].save(path, save_all=True, append_images=there_and_back[1:], duration=durations, loop=0)
