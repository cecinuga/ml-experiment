"""Train one stage and watch it live in MLflow.

  uv run scripts/train.py decoder                      # STWM's only training stage
  uv run scripts/train.py decoder --resume checkpoints/decoder/<run>/last.pt
  uv run scripts/train.py dynamics                     # optional world-model probe
  uv run scripts/train.py jepa                         # fallback: train the encoder from scratch
  uv run scripts/train.py decoder --config configs/smoke.toml --set decoder.steps=50

To watch, in another terminal:  uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db   ->  http://localhost:5000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stwm  # noqa: E402,F401  (loads .env and finds ../utils when it is not installed)
from stwm_utils.config import load_config  # noqa: E402
from stwm_utils.training import train_decoder, train_dynamics, train_jepa  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["decoder", "dynamics", "jepa"],
                   help="decoder: STWM's only training stage; dynamics: the optional next-latent predictor; "
                        "jepa: the fallback encoder, trained from scratch")
    p.add_argument("--config", default="configs/stwm.toml", metavar="PATH",
                   help="TOML config; every key and its default is in ../utils/stwm_utils/config.py (default: %(default)s)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set decoder.lr=5e-4 (repeatable)")
    p.add_argument("--resume", default=None, metavar="PATH",
                   help="continue from a last.pt checkpoint of the same stage, in the same MLflow run")
    p.add_argument("--decoder", default="checkpoints/decoder.pt", metavar="PATH",
                   help="dynamics only: reuse this decoder checkpoint's latent statistics, if it exists "
                        "(default: %(default)s)")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.stage == "decoder":
        out = train_decoder(cfg, resume=a.resume)
    elif a.stage == "dynamics":
        out = train_dynamics(cfg, decoder_ckpt=a.decoder, resume=a.resume)
    else:
        out = train_jepa(cfg, resume=a.resume)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
