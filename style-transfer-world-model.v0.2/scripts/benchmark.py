"""Benchmark STWM v0.2 on MPI Sintel (Track A): the protocol of the feed-forward video style transfer papers.

  uv run ../utils/scripts/get_sintel.py                              # once: 10 clips with ground-truth flow
  uv run ../utils/scripts/get_paintings.py --count 10 --out ../datasets/sintel/styles --exclude ../datasets/davis/train/paintings ../datasets/davis/test/paintings
  uv run scripts/benchmark.py --time-judges 8                        # time every judge and method, then exit
  uv run scripts/benchmark.py                                        # STWM at 5 alphas, the anchors, AdaIN
  uv run scripts/benchmark.py --entities 1 --style-entities 1 --out outputs/bench-single   # v0.1's single map
  uv run scripts/benchmark.py --methods input --external ccpl=outputs/ccpl --out outputs/bench-ccpl

The protocol, every score and every shared option are explained in v0.1's docs/benchmark.md; the
entity options are the ones of stylize.py, with defaults from the [entity] section of the config.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.config import Config  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.options import KEYS, add_entity_args  # noqa: E402
from stwm.pipeline import STWM  # noqa: E402
from stwm_utils import bench  # noqa: E402


def add_options(p, m) -> None:
    add_entity_args(p)


if __name__ == "__main__":
    bench.main(__doc__, lambda ckpt, cfg: STWM.from_checkpoint(ckpt, cfg.run.device, cfg.entity), add_options,
               lambda a: {k: getattr(a, k) for k in KEYS if getattr(a, k, None) is not None}, Config)
