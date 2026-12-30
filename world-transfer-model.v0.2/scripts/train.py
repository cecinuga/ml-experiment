"""Train the World Transfer Model on a dataset written by get_dataset.py: toy, medium or big."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtm.config import load_config  # noqa: E402
from wtm.training import train  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/train.py --config configs/toy.toml                  # minutes on a CPU: does the architecture work?
  uv run scripts/train.py --config configs/medium.toml
  uv run scripts/train.py --config configs/big.toml                  # wants a GPU
  uv run scripts/train.py --config configs/toy.toml --set transfer.w_light=0      # an ablation
  uv run scripts/train.py --config configs/smoke.toml                # seconds: does everything run?"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    conf = p.add_argument_group("configuration")
    conf.add_argument("--config", default="configs/toy.toml", metavar="PATH",
                      help="TOML file over the defaults of wtm/config.py. Default: %(default)s")
    conf.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                      help="override a config value (repeatable). Default: none")
    a = p.parse_args()
    print(f"checkpoint: {train(load_config(a.config, a.overrides))}")


if __name__ == "__main__":
    main()
