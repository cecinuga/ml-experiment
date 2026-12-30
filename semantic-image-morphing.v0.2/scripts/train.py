"""Train one painter on the photos of scripts/get_dataset.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graft.config import load_config  # noqa: E402
from graft.training import train  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/train.py --config configs/smoke.toml                 # does everything run? On drawn pictures
  uv run scripts/train.py                                             # the painter of the README
  uv run scripts/train.py --set run.bfloat16=true                     # on a CPU with AMX: about 3 times faster
  uv run scripts/train.py --set loss.texture=1 --set run.name=rough   # another weight, another name"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    conf = p.add_argument_group("configuration")
    conf.add_argument("--config", default=None, metavar="PATH",
                      help="TOML file over the defaults of graft/config.py. Default: none")
    conf.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                      help="override a config value (repeatable). Default: none")
    a = p.parse_args()
    print(f"checkpoint: {train(load_config(a.config, a.overrides))}")


if __name__ == "__main__":
    main()
