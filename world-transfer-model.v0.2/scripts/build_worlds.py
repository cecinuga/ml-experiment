"""Build the world store: one file per world, from photos sorted by world and the purposes of a checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtm.data import load_photos  # noqa: E402
from wtm.store import build_worlds  # noqa: E402
from wtm.training import load_checkpoint  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/build_worlds.py checkpoints/wtm-seed0.pt                   # the worlds of dataset/train
  uv run scripts/build_worlds.py checkpoints/wtm-seed0.pt --split test      # and those never trained on: harbour, snow"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="written by train.py")
    g = p.add_argument_group("the worlds")
    g.add_argument("--split", default="train", help="folder of the dataset to take them from (default: %(default)s)")
    g.add_argument("--entities", type=int, default=400, help="references to keep per world (default: %(default)s)")
    g.add_argument("--data", help="the dataset (default: the one of the checkpoint)")
    g.add_argument("--out", type=Path, default=Path("worlds"), help="folder to write to (default: %(default)s)")
    a = p.parse_args()

    net, cfg = load_checkpoint(a.checkpoint)
    cfg.data.dir = a.data or cfg.data.dir
    photos = load_photos(cfg.data, a.split, cfg.data.train_scenes, precision=cfg.run.precision)
    for name, world in build_worlds(photos, net.purpose, a.entities).items():
        path = a.out / f"{name}.pt"
        if path.exists() and a.split != "train":        # a world that was trained on keeps its larger bank
            print(f"{path} is already there, from other photos: kept")
            continue
        world.save(path)
        print(f"{path}: {len(world.names)} entities, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
