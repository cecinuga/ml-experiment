"""Benchmark STWM on MPI Sintel (Track A): the protocol of the feed-forward video style transfer papers.

  uv run ../utils/scripts/get_sintel.py                              # once: 10 clips with ground-truth flow
  uv run ../utils/scripts/get_paintings.py --count 10 --out ../datasets/sintel/styles --exclude ../datasets/davis/train/paintings ../datasets/davis/test/paintings
  uv run scripts/benchmark.py --time-judges 8                        # time every judge and method, then exit
  uv run scripts/benchmark.py                                        # STWM at 5 alphas, the anchors, AdaIN
  uv run scripts/benchmark.py --resume                               # continue an interrupted run in --out
  uv run scripts/benchmark.py --export-inputs outputs/bench-inputs   # the exact frames and styles, for other code
  uv run scripts/benchmark.py --methods input --external ccpl=outputs/ccpl --out outputs/bench-ccpl

docs/benchmark.md explains every score, method and option.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.pipeline import STWM  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm_utils import bench  # noqa: E402


def add_options(p, m) -> None:
    m.add_argument("--bands", type=float, nargs="+", default=None, metavar="SIGMA",
                   help="STWM's multi-band transfer, as in stylize.py (default: no split)")


if __name__ == "__main__":
    bench.main(__doc__, lambda ckpt, cfg: STWM.from_checkpoint(ckpt, cfg.run.device), add_options,
               lambda a: {"bands": a.bands})
