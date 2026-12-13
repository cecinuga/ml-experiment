"""Train STWM v0.2's modules, each stage live in the dashboard.

  uv run scripts/train.py decoder                      # the decoder D (the same stage and checkpoint as v0.1)
  uv run scripts/train.py affinity                     # the neighbour predictor that marks entity boundaries
  uv run scripts/train.py decoder --config configs/smoke.toml   # two-minute check on procedural data
  uv run scripts/train.py decoder --resume checkpoints/decoder/<run id>/last.pt

A decoder trained with v0.1 works here unchanged: copy (or point --ckpt at) its checkpoints/decoder.pt.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.affinity import train_affinity  # noqa: E402  (importing stwm also finds ../utils when it is not installed)
from stwm.config import load_config  # noqa: E402
from stwm_utils.training import train_decoder, train_dynamics, train_jepa  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["decoder", "affinity", "dynamics", "jepa"],
                   help="decoder: the only stage STWM needs; affinity: the optional neighbour predictor "
                        "(needs a decoder checkpoint for its encoder and latent statistics); dynamics: the "
                        "optional next-latent predictor; jepa: the from-scratch encoder fallback")
    p.add_argument("--config", default="configs/stwm.toml", metavar="PATH",
                   help="config file; every key and its default is in stwm/config.py and ../utils/stwm_utils/config.py "
                        "(default: %(default)s)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set affinity.steps=500 (repeatable)")
    p.add_argument("--resume", default=None, metavar="PATH", help="continue from a stage's last.pt")
    p.add_argument("--decoder", default="checkpoints/decoder.pt", metavar="PATH",
                   help="decoder checkpoint the affinity and dynamics stages take the encoder and latent statistics "
                        "from (default: %(default)s)")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.stage == "decoder":
        out = train_decoder(cfg, resume=a.resume)
    elif a.stage == "affinity":
        out = train_affinity(cfg, decoder_ckpt=a.decoder, resume=a.resume)
    elif a.stage == "dynamics":
        out = train_dynamics(cfg, decoder_ckpt=a.decoder, resume=a.resume)
    else:
        out = train_jepa(cfg, resume=a.resume)
    print(f"checkpoint: {out}")


if __name__ == "__main__":
    main()
