"""Train the street segmenter; every number and picture of the run goes to MLflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stwm_utils.config import load_config  # noqa: E402

from worldswap.config import Config  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/train.py --config configs/smoke.toml                       # two minutes, toy streets, no download
  uv run scripts/train.py --config configs/street-finetune.toml             # the real run, from published weights
  uv run scripts/train.py --config configs/street.toml --set train.batch=8  # from random weights; any setting can change
  uv run scripts/train.py --resume checkpoints/street-finetune/last.pt      # go on after a stop, in the same MLflow run
  uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db        # watch it at http://127.0.0.1:5000
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("settings")
    g.add_argument("--config", type=Path, help="TOML file with the settings that differ from the defaults (default: none)")
    g.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="change one setting; can be repeated")
    g = p.add_argument_group("resuming")
    g.add_argument("--resume", type=Path, help="last.pt of a stopped run; its own settings are used, --set still applies (default: none)")
    args = p.parse_args()
    if args.resume and args.config:
        p.error("--resume brings its own settings: drop --config, and change single ones with --set")

    from worldswap.training import resumed_config, train  # after the arguments: --help should not load PyTorch

    cfg = resumed_config(args.resume, args.set) if args.resume else load_config(args.config, args.set, Config)
    try:
        train(cfg, args.resume)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
