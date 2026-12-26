"""Token WTM with one transformation at a time: the shape of one entity in the colours of another.

The model's code has a part for shape and a part for colour. Nothing in training swaps them, so this is a test of the
split: take the shape part of an entity of one world and the colour part of its match in another world, and measure
which of the two the drawing resembles.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate import sheet  # noqa: E402
from wtm.bank import cut_out  # noqa: E402
from wtm.layers import SHAPE_CODE  # noqa: E402
from wtm.training import UNSEEN_WORLDS, load_checkpoint  # noqa: E402
from wtm.worlds import PARTS, PURPOSES, VARIETY, make_worlds  # noqa: E402

WORLDS = 20


def overlap(a: Tensor, b: Tensor) -> float:
    """Mean IoU of two sets of silhouettes (N, H, W) in 0-1."""
    a, b = a > 0.5, b > 0.5
    return ((a & b).sum((1, 2)) / (a | b).sum((1, 2)).clamp_min(1)).mean().item()


def colour_error(a: Tensor, b: Tensor) -> float:
    """Mean absolute difference of the mean colours of two sets of cut-outs (N, 4, H, W)."""
    means = [(c[:, :3] * c[:, 3:]).sum((2, 3)) / c[:, 3:].sum((2, 3)).clamp_min(1e-3) for c in (a, b)]
    return (means[0] - means[1]).abs().mean().item()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", type=Path, help="Token WTM checkpoints")
    p.add_argument("--pairs", type=int, default=512, help="pairs of entities. Default: %(default)s")
    p.add_argument("--sheet", type=Path, help="write the first eight pairs to this PNG. Default: none")
    a = p.parse_args()
    g = torch.Generator().manual_seed(0)
    worlds = make_worlds(WORLDS, UNSEEN_WORLDS)
    purpose = torch.randint(0, len(PURPOSES), (a.pairs, 1), generator=g)
    here = torch.randint(0, WORLDS, (a.pairs, 1), generator=g)
    there = (here + torch.randint(1, WORLDS, (a.pairs, 1), generator=g)) % WORLDS
    one, two = (cut_out(worlds, w, purpose, VARIETY * torch.randn(a.pairs, 1, PARTS, 7, generator=g), g, 0.0)[:, 0]
                for w in (here, there))
    print(f"{'':34}{'silhouette IoU':>22}{'colour error':>22}\n{'':34}{'with one':>11}{'with two':>11}"
          f"{'to one':>11}{'to two':>11}\n{'one itself':34}{1:11.2f}{overlap(one[:, 3], two[:, 3]):11.2f}"
          f"{0:11.3f}{colour_error(one, two):11.3f}")
    for path in a.checkpoints:
        net = load_checkpoint(path)
        codes = net.encoder(one), net.encoder(two)
        drawn = net.decoder(torch.cat([codes[0][:, :SHAPE_CODE], codes[1][:, SHAPE_CODE:]], 1))
        print(f"{path.stem + ': shape one, colour two':34}"
              + "".join(f"{overlap(drawn[:, 3], c[:, 3]):11.2f}" for c in (one, two))
              + "".join(f"{colour_error(drawn, c):11.3f}" for c in (one, two)))
    if a.sheet:
        other = net.decoder(torch.cat([codes[1][:, :SHAPE_CODE], codes[0][:, SHAPE_CODE:]], 1))
        shown = {"one": one, "two": two, "shape 1, colour 2": drawn, "shape 2, colour 1": other}
        sheet({k: c[:8, :3] * c[:8, 3:] + 1 - c[:8, 3:] for k, c in shown.items()}, a.sheet, zoom=5)


if __name__ == "__main__":
    main()
