"""Send a photo of the dataset to another world, and draw what went in, what was chosen and what came out."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtm.data import load_photos, to_float  # noqa: E402
from wtm.pipeline import Options, match, paste, redraw  # noqa: E402
from wtm.pretrained import Appearance, Autoencoder, half_precision  # noqa: E402
from wtm.store import World, choose_world  # noqa: E402
from wtm.training import load_checkpoint  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --world forest
  uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --prompt "a sunny day by the ocean"
  uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --like holiday.jpg         # the world of a picture
  uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --world farm --beta 0      # every entity on its own"""


def titled(picture: np.ndarray, title: str) -> np.ndarray:
    """A picture (H, W, 3) uint8 RGB under a line of text."""
    bar = np.full((24, picture.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.concatenate([bar, picture]), 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255,) * 3)


def as_uint8(picture: torch.Tensor) -> np.ndarray:
    return (picture.permute(1, 2, 0) * 255).round().byte().numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="written by train.py")
    g = p.add_argument_group("the input scene")
    g.add_argument("--split", default="test", help="folder of the dataset (default: %(default)s)")
    g.add_argument("--photo", type=int, default=0, metavar="N", help="its N-th photo (default: %(default)s)")
    g.add_argument("--data", help="the dataset (default: the one of the checkpoint)")
    g = p.add_argument_group("the reference world, one of")
    which = g.add_mutually_exclusive_group()
    which.add_argument("--world", help="its name")
    which.add_argument("--prompt", metavar="TEXT", help="words that describe it")
    which.add_argument("--like", type=Path, metavar="PICTURE", help="a picture of it (default: the farthest world)")
    g.add_argument("--worlds", type=Path, default=Path("worlds"), help="written by build_worlds.py (default: %(default)s)")
    g = p.add_argument_group("how")
    default = Options()
    g.add_argument("--k", type=int, default=default.k, help="candidates per entity (default: %(default)s)")
    g.add_argument("--beta", type=float, default=default.beta,
                   help="weight of the relations between the chosen entities, 0 = none (default: %(default)s)")
    g.add_argument("--recompose", choices=["pixels", "latent"], default=default.recompose,
                   help="put the entities together after or before decoding (default: %(default)s)")
    g.add_argument("--beam", type=int, default=default.beam, help="width of the search, 1 = greedy (default: %(default)s)")
    p.add_argument("--out", type=Path, default=Path("outputs/infer.png"), help="picture to write (default: %(default)s)")
    a = p.parse_args()

    net, cfg = load_checkpoint(a.checkpoint)
    cfg.data.dir = a.data or cfg.data.dir
    photos = load_photos(cfg.data, a.split, cfg.data.val_scenes if a.split == "val" else -1, precision=cfg.run.precision)
    if not 0 <= a.photo < len(photos.lines):
        raise SystemExit(f"--photo {a.photo}: {a.split} has the photos 0 to {len(photos.lines) - 1}")
    worlds = [World.load(f) for f in sorted(a.worlds.glob("*.pt"))]
    if not worlds:
        raise SystemExit(f"No worlds in {a.worlds}. Run scripts/build_worlds.py {a.checkpoint} first.")

    if a.world:
        ranked = [(w.name, 1.0) for w in worlds if w.name == a.world]
        if not ranked:
            raise SystemExit(f"--world {a.world}: choose one of {', '.join(w.name for w in worlds)}")
    elif a.prompt:
        ranked = choose_world(worlds, a.prompt)
    elif a.like:
        picture = cv2.imread(str(a.like))
        if picture is None:
            raise SystemExit(f"--like {a.like}: not a picture")
        side = cfg.data.scene_side
        look = Appearance()(to_float(cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), (side, side))[None]))
        ranked = choose_world(worlds, look=look[0])
    else:
        ranked = choose_world(worlds, look=photos.look[a.photo])[::-1]
    print("worlds: " + ", ".join(f"{name} {score:.2f}" for name, score in ranked))
    world = next(w for w in worlds if w.name == ranked[0][0])

    autoencoder = Autoencoder(half=half_precision(cfg.run.precision, torch.device("cpu")))
    e, cut = photos.scene(a.photo)
    began = time.perf_counter()
    try:
        choice = match(net.purpose(e), e.region, world, Options(a.k, a.beta, a.beam))
        new = world.pick(choice.chosen)
        drawing = redraw(net, autoencoder, e, cut.labels, new, recompose=a.recompose)
    except ValueError as error:
        raise SystemExit(f"Photo {a.photo}: {error}") from error
    print(f"{len(e)} entities in {time.perf_counter() - began:.2f} s")
    for n, (name, chosen) in enumerate(zip(e.names, choice.chosen.tolist())):
        others = ", ".join(world.names[c] for c in choice.candidates[n].tolist() if c != chosen)
        print(f"  {name:>16} -> {world.names[chosen]:16} (others: {others})")

    side = cfg.data.scene_side
    tiles = [cv2.resize(np.where(c[3:].permute(1, 2, 0) > 127, c[:3].permute(1, 2, 0), 255).astype(np.uint8),
                        (side // 4,) * 2, interpolation=cv2.INTER_AREA) for c in new.value[:16]]
    tiles += [np.full((side // 4, side // 4, 3), 255, np.uint8)] * (16 - len(tiles))
    chosen = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, 16, 4)])
    home = photos.worlds[photos.world[a.photo]]
    sheet = np.concatenate([titled(cut.image, f"input: {home}"), titled(chosen, f"chosen from: {world.name}"),
                            titled(as_uint8(drawing.picture), "World Transfer Model"),
                            titled(as_uint8(paste(e, cut.labels, new, drawing.placement)), "pasted, no network")], 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(a.out)


if __name__ == "__main__":
    main()
