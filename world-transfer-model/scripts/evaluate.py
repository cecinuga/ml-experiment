"""Score checkpoints and the baselines on worlds seen and never seen in training, and draw the comparison."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtm.evaluate import (counterpart, network_transfer, paste_transfer, picture_scores, run,  # noqa: E402
                          tolerance_sweep, transfer_set)
from wtm.training import TRAIN_WORLDS, UNSEEN_WORLDS, load_checkpoint  # noqa: E402
from wtm.tolerance import Tolerances  # noqa: E402
from wtm.worlds import VARIETY, make_worlds, render  # noqa: E402

EXAMPLES = """examples:
  uv run scripts/evaluate.py checkpoints/token-seed*.pt checkpoints/field-seed*.pt --out results.json
  uv run scripts/evaluate.py checkpoints/token-seed0.pt --judge checkpoints/judge.pt --out results.json
  uv run scripts/evaluate.py checkpoints/token-seed0.pt checkpoints/field-seed0.pt --sheets outputs"""
TOLERANCES = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
NAMES = {"token + detail": "A: Token", "field + detail": "B: Field"}


def summarise(rows: list[dict[str, float]]) -> dict[str, list[float]]:
    """Mean and spread (largest minus smallest) over the seeds."""
    return {k: [float(np.mean([r[k] for r in rows])), float(np.ptp([r[k] for r in rows]))] for k in rows[0]}


def title_bar(text: str, width: int, height: int = 26) -> np.ndarray:
    """A white bar (height, width, 3) with a line of text, to put above a picture."""
    bar = np.full((height, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (2, height - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)
    return bar


def sheet(columns: dict[str, torch.Tensor], path: Path, zoom: int = 3) -> None:
    """Write pictures (N, 3, H, W) in 0-1 side by side as a PNG: one named column each, one row per scene."""
    strips = []
    for name, pictures in columns.items():
        tiles = (pictures.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()[..., ::-1]
        tiles = [cv2.resize(t, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST) for t in tiles]
        tiles = [cv2.copyMakeBorder(t, 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        strips.append(np.concatenate([title_bar(name, tiles[0].shape[1]), *tiles]))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(strips, 1))


def draw(transfers: dict, folder: Path, scenes: int = 6, k: int = 4) -> None:
    """The first scenes of worlds never seen, not picked by hand: every method at tolerance 0, then the size
    knob. The networks are drawn with `keep_detail`."""
    t = transfer_set(make_worlds(20, UNSEEN_WORLDS), scenes, 5, seed=7)
    ways = {NAMES.get(name, name.split(",")[0]): group[0] for name, group in transfers.items()
            if name != "unchanged input" and f"{name} + detail" not in transfers}
    exact = render(counterpart(t, Tolerances()), t.worlds)[0]
    sheet({"input": t.image, "true counterpart": exact} | {n: run(f, t, Tolerances(), k) for n, f in ways.items()},
          folder / "transfers.png")
    values = (0.0, 0.1, 0.3, float("inf"))
    for name, way in ways.items():
        sheet({"input": t.image} | {f"size within {v:g}": run(way, t, Tolerances(size=v), k) for v in values},
              folder / f"knob-{name.split(':')[0].lower()}.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="*", type=Path, help="networks to score; seeds of one model are averaged")
    p.add_argument("--judge", type=Path, help="checkpoint of the judge: adds the tolerance test. Default: none")
    p.add_argument("--scenes", type=int, default=512, help="scenes per table of worlds. Default: %(default)s")
    p.add_argument("--k", type=int, default=4, help="entities retrieved per object. Default: %(default)s")
    p.add_argument("--threads", type=int, default=torch.get_num_threads(), help="CPU threads. Default: all")
    p.add_argument("--out", type=Path, help="write every number to this JSON file. Default: none")
    p.add_argument("--sheets", type=Path, help="only draw pictures of the first scenes into this folder. Default: none")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    transfers = defaultdict(list)
    transfers["unchanged input"].append(lambda image, *_: image)
    transfers["paste, no learned weights"].append(paste_transfer)
    for path in a.checkpoints:
        net, name = load_checkpoint(path), path.stem.rsplit("-seed", 1)[0]
        transfers[name].append(network_transfer(net))
        transfers[f"{name} + detail"].append(network_transfer(net, detail=True))
    if a.sheets:
        draw(transfers, a.sheets, k=a.k)
        return
    results: dict = {"pictures": {}, "tolerances": {}}
    tol = Tolerances()
    for table, seed, n in (("worlds seen in training", TRAIN_WORLDS, 100), ("worlds never seen", UNSEEN_WORLDS, 20)):
        t = transfer_set(make_worlds(n, seed), a.scenes, 5, seed=7)
        g = torch.Generator().manual_seed(8)
        individuals = VARIETY * torch.randn(t.scenes.jitter.shape, generator=g)
        scores = {"other true individuals": summarise(
            [picture_scores(render(counterpart(t, tol, individuals), t.worlds)[0], t, tol)])}
        for name, group in transfers.items():
            scores[name] = summarise([picture_scores(run(f, t, tol, a.k), t, tol) for f in group])
        results["pictures"][table] = scores
        print(f"\n{table}, {a.scenes} scenes\n{'':28}" + "".join(f"{k:>13}" for k in next(iter(scores.values()))))
        for name, s in scores.items():
            print(f"{name:28}" + "".join(f"{m:8.3f}{f'~{r:.2f}' if len(transfers.get(name, ())) > 1 else '':>5}"
                                         for m, r in s.values()), flush=True)
        if a.judge and n == 20:
            judge = load_checkpoint(a.judge)
            for name, group in transfers.items():
                if name == "unchanged input":
                    continue
                rows = tolerance_sweep(group[0], judge, t, TOLERANCES)
                results["tolerances"][name] = rows
                print(f"\n{name}: median movement (90th percentile)\n{'':10}{'allowed':>8}{'count':>7}{'measured':>18}"
                      f"{'on true pictures':>20}{'off the plan':>14}{'(others)':>10}")
                for r in rows:
                    measured, truth = (f"{r[k]:.3f} ({r[q]:.3f})" for k, q in (("measured", "p90"),
                                                                             ("measured_truth", "p90_truth")))
                    print(f"{r['invariant']:10}{r['asked']:8.2f}{r['count']:7}{measured:>18}{truth:>20}"
                          f"{r['off']:14.3f}{r['off_truth']:10.3f}")
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
