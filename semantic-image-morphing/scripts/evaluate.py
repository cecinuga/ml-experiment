"""Score trained networks: are the ends of a morph kept, and is its middle more than a cross-fade."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphing.data import Photos  # noqa: E402
from morphing.evaluate import (Look, describe_codes, principal_components, rebuild, rebuild_linear,  # noqa: E402
                               score_ends, score_middles)
from morphing.interpolate import morph  # noqa: E402
from morphing.pictures import enlarge, to_uint8, write_picture  # noqa: E402
from morphing.training import load_checkpoint  # noqa: E402
from stwm_utils.scripting import grid_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OTHERS = {"test": "val", "val": "train"}        # where the photos that are in no pair come from
Scores = dict[str, dict[str, float]]            # {table: {column: value}} of one network
EXAMPLES = """examples:
  uv run scripts/evaluate.py checkpoints/car-dog.pt                              # on the test photos
  uv run scripts/evaluate.py checkpoints/vae64-*.pt --split val                  # while choosing settings
  uv run scripts/evaluate.py checkpoints/vae64-*.pt --out outputs/scores.json
  uv run scripts/evaluate.py checkpoints/car-dog.pt --sheet outputs/pairs.png    # look at it: the first 8 pairs"""


def pick(folder: Path, size: int, per_domain: int, seed: int = 0) -> list[torch.Tensor]:
    """`per_domain` random photos (or all, if there are fewer) of each of the first two domains, (N, 3, S, S) each."""
    photos, rng = Photos(folder, size), np.random.default_rng(seed)
    groups = [rng.permutation(photos.of_domain(d).numpy()) for d in (0, 1)]
    count = min(per_domain, *map(len, groups))
    return [torch.stack([photos[int(i)][0] for i in g[:count]]) for g in groups]


def score_classical(dataset: Path, split: str, pairs: int, size: int, count: int) -> Scores:
    """The same photos after PCA with `count` components, found on all the training photos of the smaller domain and as
    many of the other. Its middles are cross-fades, so only the ends have scores."""
    x = torch.cat(pick(dataset / split, size, pairs))
    mean, basis = principal_components(torch.cat(pick(dataset / "train", size, sys.maxsize)), count)
    return {"photos": score_ends(rebuild_linear(mean, basis, x), x)}


def score(path: Path, look: Look, dataset: Path, split: str, pairs: int) -> Scores:
    """Every score of one network."""
    net, cfg = load_checkpoint(path)
    x_a, x_b = pick(dataset / split, cfg.data.image_size, pairs)
    others = torch.cat(pick(dataset / OTHERS[split], cfg.data.image_size, pairs))
    both = torch.cat([x_a, x_b])
    return {"photos": score_ends(rebuild(net, both), both), "codes": describe_codes(net, both)} | {
        f"middle: {name}": scores for name, scores in score_middles(net, look, x_a, x_b, others).items()}


def table(results: dict[str, list[Scores]]) -> str:
    """Markdown. Networks that differ only in the seed share a line: their mean, and after ~ how far apart they are."""
    lines = []
    first = next(iter(results.values()))[0]
    for title, columns in first.items():
        lines += [f"\n{title}", f"| network | {' | '.join(columns)} |", "|---" * (len(columns) + 1) + "|"]
        for name, seeds in results.items():
            if title not in seeds[0]:
                continue
            cells = []
            for column in columns:
                values = [s[title][column] for s in seeds]
                spread = f" ~{max(values) - min(values):.2g}" if len(values) > 1 else ""
                cells.append(f"{np.mean(values):.3f}{spread}")
            lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def draw_pairs(path: Path, dataset: Path, split: str, count: int = 8) -> np.ndarray:
    """A row for each of the first `count` pairs: the photo, its morph in 8 pictures, the other photo."""
    net, cfg = load_checkpoint(path)
    x_a, x_b = pick(dataset / split, cfg.data.image_size, count)
    return grid_image([[enlarge(to_uint8(x), 2) for x in (a, *morph(net, a, b, 8), b)] for a, b in zip(x_a, x_b)])


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", type=Path, help="networks to score: files written by scripts/train.py")
    g = p.add_argument_group("photos")
    g.add_argument("--split", choices=list(OTHERS), default="test", help="test, or val while you are still choosing "
                   "settings. Default: %(default)s")
    g.add_argument("--pairs", type=int, default=250, metavar="N", help="random pairs to morph. Default: %(default)s")
    g.add_argument("--dataset", type=Path, default=ROOT / "dataset", metavar="FOLDER", help="Default: dataset/ of this "
                   "project")
    g = p.add_argument_group("output")
    g.add_argument("--out", type=Path, metavar="FILE", help="every number of every network as JSON. Default: none")
    g.add_argument("--sheet", type=Path, metavar="FILE", help="only draw the first 8 pairs with the first network. "
                   "Default: none")
    a = p.parse_args()
    if missing := [str(c) for c in a.checkpoints if not c.is_file()]:
        p.error(f"no such file: {', '.join(missing)}. Trained weights are not in git: scripts/train.py writes them")
    if a.pairs < 2:
        p.error("--pairs must be at least 2: the kernel distance needs a spread")
    return a


def main() -> None:
    a = parse()
    if a.sheet:
        write_picture(a.sheet, draw_pairs(a.checkpoints[0], a.dataset, a.split))
        print(f"wrote {a.sheet}")
        return
    look, results = Look(), defaultdict(list)
    for path in a.checkpoints:
        results[re.sub(r"-seed\d+$", "", path.stem)].append(score(path, look, a.dataset, a.split, a.pairs))
    shapes = {(cfg.data.image_size, cfg.model.latent_dim) for _, cfg in map(load_checkpoint, a.checkpoints)}
    for size, count in sorted(shapes):
        results[f"PCA, {count} numbers for {size} pixels"] = [score_classical(a.dataset, a.split, a.pairs, size, count)]
    print(table(results))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(results, indent=1), "utf-8")


if __name__ == "__main__":
    main()
