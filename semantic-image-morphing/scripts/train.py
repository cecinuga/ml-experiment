"""Train one beta-VAE on the photos of scripts/get_dataset.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphing.config import load_config  # noqa: E402
from morphing.training import train  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/train.py --config configs/smoke.toml                 # seconds, on drawn pictures: does everything run?
  uv run scripts/train.py                                             # the baseline: squared error + KL
  uv run scripts/train.py --config configs/perceptual.toml            # sharper: with the VGG16 term
  uv run scripts/train.py --set run.bfloat16=true                     # on a CPU with AMX: 2 to 5 times faster
  uv run scripts/train.py --set loss.beta=0.1 --set run.seed=1"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    conf = p.add_argument_group("configuration")
    conf.add_argument("--config", default=None, metavar="PATH",
                      help="TOML file over the defaults of morphing/config.py. Default: none")
    conf.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                      help="override a config value (repeatable). Default: none")
    a = p.parse_args()
    print(f"checkpoint: {train(load_config(a.config, a.overrides))}")


if __name__ == "__main__":
    main()
