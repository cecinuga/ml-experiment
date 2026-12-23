"""Train SF-InstUNet or its plain U-Net baseline on the drawn scenes, live in MLflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfunet.config import load_config  # noqa: E402
from sfunet.training import train  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/train.py                                                  # SF-InstUNet, the published settings
  uv run scripts/train.py --set model.kind=plain                           # the plain U-Net baseline
  uv run scripts/train.py --set data.style_aug=false --set run.seed=1
  uv run scripts/train.py --config configs/smoke.toml                      # a few seconds: does everything run?
  MLFLOW_TRACKING_URI=http://localhost:5000 uv run scripts/train.py        # record on an MLflow server"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    conf = p.add_argument_group("configuration")
    conf.add_argument("--config", default="configs/scenes.toml", metavar="PATH",
                      help="config file; every key and its default is in sfunet/config.py. Default: %(default)s")
    conf.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                      help="override a config value, e.g. --set train.steps=2000 (repeatable). Default: none")
    return p.parse_args(argv)


def main() -> None:
    a = parse_args()
    print(f"checkpoint: {train(load_config(a.config, a.overrides))}")


if __name__ == "__main__":
    main()
