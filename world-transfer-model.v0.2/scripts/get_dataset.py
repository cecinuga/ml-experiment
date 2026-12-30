"""Download the photos of the World Transfer Model: toy, medium or big, sorted by world, every object cut out.

The photos, the maps and the rules that say which world a photo shows are those of `../world-transfer-model`: COCO 2017
with its panoptic labels and LVIS. That script is used here as it is, not copied. What this one adds are the three
sizes. A run looks at what is on the disk and gets only what is missing, so going from toy to big keeps the toy's photos.
"""

from __future__ import annotations

import argparse
import http.client
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "world-transfer-model"
sys.path.insert(0, str(SHARED / "scripts"))

import get_dataset as shared  # noqa: E402  (this file runs as __main__, so the name is free)

SIZES = {  # photos of each world, -1 = all there are; what configs/<size>.toml trains on
    "toy": {"train": 200, "val": 40, "test": -1},
    "medium": {"train": 1000, "val": 100, "test": -1},
    "big": {"train": -1, "val": 200, "test": -1},
}
EXAMPLES = """examples:
  uv run scripts/get_dataset.py toy                               # 1.5 GB of labels, 0.4 GB of photos
  uv run scripts/get_dataset.py medium                            # the same labels, and the photos that are missing
  uv run scripts/get_dataset.py big
  uv run scripts/get_dataset.py --check                           # only say what is there
  uv run scripts/get_dataset.py --raw ../world-transfer-model/dataset/raw     # labels that are already downloaded"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("how much")
    g.add_argument("size", nargs="?", choices=SIZES, default="toy", help="default: %(default)s")
    g = p.add_argument_group("what and where")
    g.add_argument("--worlds", type=Path, default=SHARED / "configs/worlds.toml",
                   help="the worlds to look for (default: those of ../world-transfer-model)")
    g.add_argument("--out", type=Path, default=ROOT / "dataset", help="train, val and test go here (default: dataset)")
    g.add_argument("--raw", type=Path, default=ROOT / "dataset/raw",
                   help="label archives, 2.4 GB, are kept here (default: dataset/raw)")
    g.add_argument("--threads", type=int, default=32, help="parallel downloads (default: %(default)s)")
    g.add_argument("--check", action="store_true", help="only say what is there and what is missing")
    g.add_argument("--sheet", type=Path, help="only draw examples of the dataset in --out into this picture")
    a = p.parse_args()

    if a.sheet:
        shared.draw_sheet(a.out, a.sheet, 0)
        return
    try:
        shared.build(a.out, a.raw, a.worlds, SIZES[a.size], a.threads, a.check)
    except (KeyboardInterrupt, OSError, http.client.HTTPException) as e:
        raise SystemExit(f"\nStopped: {str(e) or type(e).__name__}\n"
                         "Run the same command again, it goes on from here.") from e


if __name__ == "__main__":
    main()
