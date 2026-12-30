"""Give the object of photo A the appearance of the object of photo B. Its shape, its place and its background stay."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from stwm_utils.data import read_image, write_image
from stwm_utils.scripting import grid_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graft.features import Features  # noqa: E402
from graft.objects import find_object, object_in_box  # noqa: E402
from graft.training import load_painter  # noqa: E402
from graft.transfer import KEEP, PIECES, cut_out, paint, paint_slowly, paste, prepare  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/transfer.py --a car.jpg --b dog.jpg                              # writes outputs/transfer.png
  uv run scripts/transfer.py --a car.jpg --b dog.jpg --sheet outputs/sheet.png    # and every step on the way
  uv run scripts/transfer.py --a car.jpg --b dog.jpg --box-a 40,60,420,300        # A's object is in this box
  uv run scripts/transfer.py --a car.jpg --b fur.jpg --mask-a car.png --whole-b   # outline from a file, all of B
  uv run scripts/transfer.py --a car.jpg --b dog.jpg --keep 0.2 --pieces 9        # more of B, in larger pieces
  uv run scripts/transfer.py --a car.jpg --b dog.jpg --slow                       # best quality, needs no painter"""


def outline(name: str, photo: np.ndarray, features: Features, mask: Path | None, box: str | None,
            whole: bool) -> np.ndarray:
    """(H, W) bool, by the way the user chose: a file, a box, everything, or a search."""
    if mask:
        return read_image(mask).max(2) > 127
    if box:
        try:
            left, top, right, bottom = (int(v) for v in box.split(","))
        except ValueError:
            raise SystemExit(f"--box-{name} must be four whole numbers: left,top,right,bottom") from None
        return object_in_box(photo, (left, top, right, bottom))
    return np.ones(photo.shape[:2], bool) if whole else find_object(features, photo)


def outlined(photo: np.ndarray, mask: np.ndarray, side: int = 384) -> np.ndarray:
    """The photo with a green line around the object, on a white square."""
    lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return framed(cv2.drawContours(photo.copy(), lines, -1, (0, 255, 0), max(2, max(photo.shape) // 160)), side)


def framed(photo: np.ndarray, side: int = 384) -> np.ndarray:
    """The photo scaled to fit a white square."""
    scale = side / max(photo.shape[:2])
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    out = np.full((side, side, 3), 255, np.uint8)
    out[:small.shape[0], :small.shape[1]] = small[:side, :side]
    return out


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("the two photos")
    g.add_argument("--a", type=Path, required=True, metavar="FILE", help="gives the shape, the place and the background")
    g.add_argument("--b", type=Path, required=True, metavar="FILE", help="gives the appearance")
    g = p.add_argument_group("their objects", "without any of these options the program looks for the object itself")
    for n, photo in (("a", "A"), ("b", "B")):
        one = g.add_mutually_exclusive_group()
        one.add_argument(f"--mask-{n}", type=Path, metavar="FILE", help=f"picture of the size of {photo}, white on its "
                         "object and black elsewhere. Default: none")
        one.add_argument(f"--box-{n}", metavar="L,T,R,B", help=f"box around {photo}'s object: left, top, right and "
                         "bottom in pixels. Default: none")
        one.add_argument(f"--whole-{n}", action="store_true", help=f"all of {photo} is the object. Default: off")
    g = p.add_argument_group("the mix")
    g.add_argument("--keep", type=float, default=KEEP, metavar="0..1", help="how much of A's lines and folds stays "
                   "inside its outline. Default: %(default)s")
    g.add_argument("--pieces", type=int, default=PIECES, metavar="N", help="size of the pieces of B that stay in one "
                   "piece, in cells of 4 x 4 pixels: 0 = crumbs, 5 = eyes and stripes, 10 = half a face. "
                   "Default: %(default)s")
    g = p.add_argument_group("how")
    g.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "painter-seed0.pt", metavar="FILE",
                   help="the painter, written by scripts/train.py. Default: checkpoints/painter-seed0.pt")
    g.add_argument("--slow", action="store_true", help="fit the picture itself, 60 steps, instead of asking the "
                   "painter. Default: off")
    g.add_argument("--size", type=int, default=256, metavar="PX", help="pixels on the side of the square around each "
                   "object, a multiple of 16. The memory grows with its 4th power. Default: %(default)s")
    g.add_argument("--bfloat16", action="store_true", help="half precision: faster on CPUs with AMX. Default: off")
    g = p.add_argument_group("output")
    g.add_argument("--out", type=Path, default=Path("outputs/transfer.png"), metavar="FILE", help="photo to write, as "
                   "large as A. Default: %(default)s")
    g.add_argument("--sheet", type=Path, metavar="FILE", help="also write A, B, their outlines, the bare patches and "
                   "the result side by side. Default: none")
    a = p.parse_args()
    if not 0 <= a.keep <= 1 or a.pieces < 0:
        p.error("--keep must be 0 to 1, --pieces 0 or more")
    if a.size < 32 or a.size % 16:
        p.error("--size must be a multiple of 16, at least 32")
    if not a.slow and not a.checkpoint.is_file():
        p.error(f"no such file: {a.checkpoint}. Trained weights are not in git: scripts/train.py writes them. "
                "--slow works without")
    for file in (a.a, a.b, a.mask_a, a.mask_b):
        if file and not file.is_file():
            p.error(f"no such file: {file}")
    return a


def main() -> None:
    a = parse()
    features = Features(bfloat16=a.bfloat16)
    photo_a, photo_b = read_image(a.a), read_image(a.b)
    since = time.perf_counter()
    try:
        mask_a = outline("a", photo_a, features, a.mask_a, a.box_a, a.whole_a)
        mask_b = outline("b", photo_b, features, a.mask_b, a.box_b, a.whole_b)
        cut_a, cut_b = cut_out(photo_a, mask_a, a.size), cut_out(photo_b, mask_b, a.size)
        pair = prepare(features, cut_a, cut_b, a.pieces)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if a.slow:
        square = paint_slowly(features, pair, a.keep)
    else:
        square = paint(load_painter(a.checkpoint, a.bfloat16)[0], pair, a.keep)
    result = paste(photo_a, mask_a, square, cut_a.box)
    write_image(a.out, result)
    print(f"wrote {a.out} ({time.perf_counter() - since:.1f} s)")
    if a.sheet:
        bare = paste(photo_a, mask_a, pair.mosaic, cut_a.box)
        write_image(a.sheet, grid_image([[outlined(photo_a, mask_a), outlined(photo_b, mask_b), framed(bare),
                                          framed(result)]]))
        print(f"wrote {a.sheet}: A, B, the bare patches, the result")


if __name__ == "__main__":
    main()
