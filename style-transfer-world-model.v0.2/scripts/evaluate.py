"""Check STWM v0.2 against its gates on the test set, and show the result in the dashboard.

  uv run scripts/evaluate.py                                   # test set: first 3 videos x first 3 paintings
  uv run scripts/evaluate.py --max-videos 0 --max-styles 0     # every test video with every test painting
  uv run scripts/evaluate.py --entities 1 --style-entities 1   # the same gates for v0.1's single map
  uv run scripts/evaluate.py --max-gain 1.5 --colour-mode entity

Every (video, style) pair is stylised and scored: flicker relative to the input (gate <= 1.3),
edges kept (gate >= 0.5) and, with two or more styles, the reference swap (each output must be
closest to its own style). Entity settings default to the [entity] section of the config.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.config import load_config  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.options import add_entity_args, describe, entity_options  # noqa: E402
from stwm.pipeline import CACHE_MB, CHUNK, STWM  # noqa: E402
from stwm_utils import evaluation  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    evaluation.add_args(p, chunk=CHUNK, cache_mb=CACHE_MB)
    add_entity_args(p)
    a = p.parse_args()
    opts = entity_options(a, p)
    cfg = load_config(a.config, a.overrides)
    model = STWM.from_checkpoint(a.ckpt, cfg.run.device, cfg.entity)
    evaluation.run(a, cfg, model, opts, f", {describe(model.settings(**opts))}")


if __name__ == "__main__":
    main()
