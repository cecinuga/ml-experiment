"""Morph one picture into another with a trained network, and write the way as a strip and as an animation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphing.data import Photos  # noqa: E402
from morphing.interpolate import PATHS, morph  # noqa: E402
from morphing.model import BetaVAE  # noqa: E402
from morphing.pictures import enlarge, read_photo, square, to_tensor, to_uint8, write_gif, write_picture  # noqa: E402
from morphing.training import load_checkpoint  # noqa: E402
from stwm_utils.scripting import grid_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CROSS_FADE = "cross-fade"
EXAMPLES = """examples:
  uv run scripts/morph.py checkpoints/car-dog.pt                                 # a test car to a test dog
  uv run scripts/morph.py checkpoints/car-dog.pt --pair 7 --compare              # above lerp and a plain cross-fade
  uv run scripts/morph.py checkpoints/car-dog.pt --a my-car.jpg --b my-dog.jpg   # photos of your own
  uv run scripts/morph.py checkpoints/car-dog.pt --out outputs/long.png --steps 16"""


def pick_pair(folder: Path, size: int, pair: int) -> list[Path]:
    """The files of pair number `pair`: one photo of each of the first two domains, in a fixed random order."""
    photos = Photos(folder, size)
    order = np.random.default_rng(0)
    groups = [order.permutation(photos.of_domain(d).numpy()) for d in (0, 1)]
    count = min(map(len, groups))
    if not 0 <= pair < count:
        raise SystemExit(f"--pair must be 0 to {count - 1}")
    return [photos.paths[g[pair]] for g in groups]


def row(net: BetaVAE, x_a: torch.Tensor, x_b: torch.Tensor, steps: int, way: str) -> np.ndarray:
    """(steps, S, S, 3) uint8: the frames of one way. The cross-fade mixes the pixels of the photos themselves."""
    if way == CROSS_FADE:
        alpha = torch.linspace(0, 1, steps)[:, None, None, None]
        return to_uint8(torch.lerp(x_a[None], x_b[None], alpha))
    return to_uint8(morph(net, x_a, x_b, steps, PATHS[way]))


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="network to use: a file written by scripts/train.py")
    g = p.add_argument_group("the two pictures", "a photo is cut to the largest square in its middle")
    g.add_argument("--a", type=Path, metavar="FILE", help="photo to start from. Default: a car of the test folder")
    g.add_argument("--b", type=Path, metavar="FILE", help="photo to end at. Default: a dog of the test folder")
    g.add_argument("--pair", type=int, default=0, metavar="N", help="which test photos to take where --a or --b is "
                   "not given. Default: %(default)s")
    g.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "test", metavar="FOLDER",
                   help="where they are. Default: dataset/test of this project")
    g = p.add_argument_group("the way")
    g.add_argument("--path", choices=list(PATHS), default="slerp", help="slerp = the arc, lerp = the straight line. "
                   "Default: %(default)s")
    g.add_argument("--steps", type=int, default=10, metavar="N", help="pictures in the strip, both ends included. "
                   "Default: %(default)s")
    g.add_argument("--compare", action="store_true", help="add the other path and a cross-fade of the photos as rows "
                   "of the strip. Default: off")
    g = p.add_argument_group("output")
    g.add_argument("--out", type=Path, default=Path("outputs/morph.png"), metavar="FILE", help="strip to write, with "
                   "the photos at its ends; the animation goes beside it as .gif. Default: %(default)s")
    g.add_argument("--gif-steps", type=int, default=40, metavar="N", help="pictures in the animation, one way; 0 = "
                   "none. Default: %(default)s")
    g.add_argument("--zoom", type=int, default=3, help="screen pixels per pixel. Default: %(default)s")
    a = p.parse_args()
    if not a.checkpoint.is_file():
        p.error(f"no such file: {a.checkpoint}. Trained weights are not in git: scripts/train.py writes them")
    if a.steps < 2 or a.gif_steps == 1 or a.gif_steps < 0 or a.zoom < 1:
        p.error("--steps must be at least 2, --gif-steps 0 or at least 2, --zoom at least 1")
    if a.out.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        p.error("--out must end in .png or .jpg; the .gif is written beside it")
    return a


def main() -> None:
    a = parse()
    net, cfg = load_checkpoint(a.checkpoint)
    size = cfg.data.image_size
    files = [a.a, a.b]
    if None in files:
        files = [given or test for given, test in zip(files, pick_pair(a.dataset, size, a.pair))]
    x_a, x_b = (to_tensor(square(read_photo(f)), size) for f in files)

    ways = [a.path] + ([w for w in (*PATHS, CROSS_FADE) if w != a.path] if a.compare else [])
    photo_a, photo_b = to_uint8(x_a), to_uint8(x_b)
    strip = [[photo_a, *row(net, x_a, x_b, a.steps, way), photo_b] for way in ways]
    write_picture(a.out, grid_image([[enlarge(f, a.zoom) for f in line] for line in strip]))
    print(f"{files[0]} -> {files[1]}\nwrote {a.out}: the photos at the ends, between them "
          + ", ".join(f"row {i} {way}" for i, way in enumerate(ways, 1)))
    if a.gif_steps:
        gif = a.out.with_suffix(".gif")
        write_gif(gif, [enlarge(f, a.zoom) for f in row(net, x_a, x_b, a.gif_steps, a.path)], seconds=4)
        print(f"wrote {gif}: {a.path}")


if __name__ == "__main__":
    main()
