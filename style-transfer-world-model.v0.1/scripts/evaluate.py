"""Check STWM against its gates on the test set, and show the result in the dashboard.

  uv run scripts/evaluate.py                                   # test set: first 3 videos x first 3 paintings
  uv run scripts/evaluate.py --max-videos 0 --max-styles 0     # every test video with every test painting
  uv run scripts/evaluate.py --videos ../datasets/davis/test/videos/davis-parkour.avi --styles ../datasets/davis/test/paintings
  uv run scripts/evaluate.py --bands 0 2 8                     # the same gates with the multi-band transfer

Every (video, style) pair is stylised and scored: flicker relative to the input (gate <= 1.3),
edges kept (gate >= 0.5) and, with two or more styles, the reference swap (each output must be
closest to its own style). The README's Gates section explains each one.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.bands import band_sigmas  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.pipeline import CACHE_MB, CHUNK, STWM  # noqa: E402
from stwm_utils import evaluation  # noqa: E402
from stwm_utils.config import load_config  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tr = evaluation.add_args(p, chunk=CHUNK, cache_mb=CACHE_MB)
    tr.add_argument("--bands", type=float, nargs="+", default=None, metavar="SIGMA",
                    help="multi-band transfer, as in stylize.py: blur sigmas in pixels, one band each. Run once "
                         "with it and once without to compare the two on the same gates (default: no split)")
    a = p.parse_args()
    try:
        band_sigmas(a.bands)
    except ValueError as e:
        p.error(str(e))
    cfg = load_config(a.config, a.overrides)
    model = STWM.from_checkpoint(a.ckpt, cfg.run.device)
    setting = f", bands {' '.join(f'{x:g}' for x in a.bands)}" if a.bands else ""
    evaluation.run(a, cfg, model, {"bands": a.bands}, setting)


if __name__ == "__main__":
    main()
