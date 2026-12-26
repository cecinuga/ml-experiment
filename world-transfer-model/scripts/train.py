"""Train one network on drawn worlds: proposal A, proposal B, an ablation, or the judge."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtm.config import load_config  # noqa: E402
from wtm.training import train  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/train.py                                            # proposal A, Token WTM
  uv run scripts/train.py --set model.kind=field                     # proposal B, Field WTM
  uv run scripts/train.py --set model.kind=judge --set data.worlds=500 --set train.steps=2000
  uv run scripts/train.py --set model.whole_world=true               # ablation: one code for the whole world
  uv run scripts/train.py --config configs/smoke.toml                # a few seconds: does everything run?"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    conf = p.add_argument_group("configuration")
    conf.add_argument("--config", default=None, metavar="PATH",
                      help="TOML file over the defaults of wtm/config.py. Default: none")
    conf.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                      help="override a config value (repeatable). Default: none")
    a = p.parse_args()
    print(f"checkpoint: {train(load_config(a.config, a.overrides))}")


if __name__ == "__main__":
    main()
