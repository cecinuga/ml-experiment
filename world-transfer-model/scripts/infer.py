"""Send one drawn scene to another world with trained networks, and show everything that goes in and what comes out.

A network has four inputs, and `main` builds them one after the other:

    image   the picture
    seen    what is in it: purpose, place, size and mask of each object, and the light. A segmenter's job, on a photo
    bank    the target world: cut-outs with their purpose. Another world is another bank and never another weight
    plan    what to draw and where, computed from seen, bank, the thresholds and k. No weights

The scene and the worlds are drawn by the code, so here `seen` and `bank` are known. A photo of your own can't be used
yet: its `seen` needs a segmenter, its `bank` real cut-outs, and the networks have only been trained on drawings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import title_bar  # noqa: E402
from wtm.bank import Bank, Observation, Plan, make_plan  # noqa: E402
from wtm.evaluate import counterpart, network_transfer, transfer_set  # noqa: E402
from wtm.judge import Judge  # noqa: E402
from wtm.tolerance import Tolerances  # noqa: E402
from wtm.training import UNSEEN_WORLDS, load_checkpoint  # noqa: E402
from wtm.worlds import CROP, OBJECTS, PURPOSES, box_sides, make_worlds, render  # noqa: E402

WORLDS = 20                 # drawn from a seed that no network was trained on
PER_PURPOSE = 5             # entities of each purpose in a bank
ZOOM = 6                    # screen pixels per pixel of the scene
COLOURS = ((60, 60, 230), (230, 140, 30), (60, 170, 60), (200, 60, 200))        # of the objects' boxes, BGR
EXAMPLES = """examples:
  uv run scripts/infer.py checkpoints/token-seed0.pt                          # scene 0, to a world that the seed picks
  uv run scripts/infer.py checkpoints/token-seed0.pt checkpoints/field-seed0.pt --seed 3 --world 12
  uv run scripts/infer.py checkpoints/token-seed0.pt --seed 3 --world 5       # the same scene, to another world
  uv run scripts/infer.py checkpoints/token-seed0.pt --seed 3 --world 12 --size inf --position inf --light inf"""


def zoomed(picture: Tensor, zoom: int = ZOOM) -> np.ndarray:
    """(3, H, W) in 0-1 to a uint8 BGR picture (zoom * H, zoom * W, 3)."""
    pixels = (picture.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()[..., ::-1]
    return cv2.resize(pixels, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)


def draw_box(canvas: np.ndarray, bottom: Tensor, sides: Tensor, colour: tuple[int, int, int], text: str = "") -> None:
    """Outline a box given by the middle of its lower side and its sides, in pixels of the scene."""
    x, y, w, h = (float(v) * ZOOM for v in (*bottom, *sides))
    left, top = round(x - w / 2), round(y - h)
    cv2.rectangle(canvas, (left, top), (round(x + w / 2), round(y)), colour, 2)
    x, y = max(left, 2), max(top - 6, 14)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(canvas, (x - 2, y - h - 2), (x + w + 2, y + 4), (255, 255, 255), cv2.FILLED)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)


def draw_bank(bank: Bank, plan: Plan, present: Tensor) -> np.ndarray:
    """The cut-outs of a world, a row per purpose. The matches of an object are outlined in its colour, the best one
    thicker."""
    cell = left = 2 * CROP
    canvas = np.full((len(PURPOSES) * cell, left + PER_PURPOSE * cell, 3), 235, np.uint8)
    for i, crop in enumerate(bank.crop[0]):
        y, x = i // PER_PURPOSE * cell, left + i % PER_PURPOSE * cell
        canvas[y:y + cell, x:x + cell] = zoomed(crop[:3] * crop[3:] + 0.92 * (1 - crop[3:]), 2)
    for row, name in enumerate(PURPOSES):
        cv2.putText(canvas, name, (3, row * cell + cell // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 40, 40), 1,
                    cv2.LINE_AA)
    for o in range(OBJECTS):
        for rank, i in enumerate(plan.index[0, o].tolist() if present[o] and not plan.keep[0, o] else ()):
            y, x = i // PER_PURPOSE * cell, left + i % PER_PURPOSE * cell
            inset = 1 + 2 * o                                               # objects may share a match
            cv2.rectangle(canvas, (x + inset, y + inset), (x + cell - inset, y + cell - inset), COLOURS[o],
                          4 if rank == 0 else 1)
    return canvas


def board(rows: list[dict[str, np.ndarray]]) -> np.ndarray:
    """Rows of named pictures of one size as a single picture."""
    lines = [np.concatenate([np.pad(np.concatenate([title_bar(name, p.shape[1]), p]), ((0, 6), (0, 6), (0, 0)),
                                    constant_values=255) for name, p in row.items()], 1) for row in rows]
    width = max(line.shape[1] for line in lines)
    return np.concatenate([np.pad(x, ((0, 0), (0, width - x.shape[1]), (0, 0)), constant_values=255) for x in lines])


def describe(seen: Observation, plan: Plan, free: Plan, purposes: list[str]) -> str:
    """The plan in words, next to what the world would like: `free` is the plan without thresholds."""
    def size_and_shift(p: Plan) -> tuple[Tensor, Tensor]:
        return ((p.log_size - seen.log_size).exp()[0],
                ((p.bottom - seen.bottom).norm(dim=-1) / p.log_size.exp())[0])

    (size, shift), (free_size, free_shift) = size_and_shift(plan), size_and_shift(free)
    rows = [f"{'object':<14}{'size':>24}{'shift, in object sizes':>28}   matches, best first"]
    for o in seen.present[0].nonzero()[:, 0].tolist():
        name = f"{o + 1} {purposes[o]}"
        if plan.keep[0, o]:
            rows.append(f"{name:<14}   no counterpart close enough in purpose: the object stays")
            continue
        matches = ", ".join(f"{PURPOSES[i // PER_PURPOSE]} {i % PER_PURPOSE + 1}" for i in plan.index[0, o].tolist())
        rows.append(f"{name:<14}{f'x{size[o]:.2f} (world: x{free_size[o]:.2f})':>24}"
                    f"{f'{shift[o]:.2f} (world: {free_shift[o]:.2f})':>28}   {matches}")
    moved, wanted = ((p.light - seen.light).norm() for p in (plan, free))
    return "\n".join(rows + [f"light: moved by {moved:.2f} (world: {wanted:.2f})"])


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", type=Path, help="networks to run: files written by scripts/train.py")
    g = p.add_argument_group("inputs 1 and 2, image and seen", "the scene to transfer, drawn by the code")
    g.add_argument("--seed", type=int, default=0, help="which scene is drawn. Default: %(default)s")
    g.add_argument("--source", type=int, metavar="W", help=f"world the scene is in, 0 to {WORLDS - 1}. "
                   "Default: picked by the seed")
    g = p.add_argument_group("input 3, bank", "the world it goes to: a network never saw any of these in training")
    g.add_argument("--world", type=int, metavar="W", help=f"world to send it to, 0 to {WORLDS - 1}. "
                   "Default: picked by the seed")
    g = p.add_argument_group("input 4, plan", "how far the result may go from the input toward the world's habits: 0 "
                             "keeps the input's value, inf takes the world's")
    g.add_argument("--size", type=float, default=0, metavar="T", help="change of the log size; 0.1 is about 10%%. "
                   "Default: 0")
    g.add_argument("--position", type=float, default=0, metavar="T", help="shift, in object sizes. Default: 0")
    g.add_argument("--light", type=float, default=0, metavar="T", help="change of the log brightness and of the "
                   "direction. Default: 0")
    g.add_argument("--purpose", type=float, default=2, metavar="T", help="an object without a counterpart within this "
                   "cosine distance stays as it is. Default: 2, always replaced")
    g.add_argument("--k", type=int, default=4, help="matches per object. Default: %(default)s")
    g = p.add_argument_group("output")
    g.add_argument("--out", type=Path, default=Path("outputs/infer.png"), help="picture to write: the inputs above, "
                   "the results and the true counterpart below. Default: %(default)s")
    a = p.parse_args()

    for name in ("source", "world"):
        if getattr(a, name) is not None and not 0 <= getattr(a, name) < WORLDS:
            p.error(f"--{name} must be 0 to {WORLDS - 1}")
    if not 1 <= a.k <= PER_PURPOSE * len(PURPOSES):
        p.error(f"--k must be 1 to {PER_PURPOSE * len(PURPOSES)}, the entities of a world")
    if not all(getattr(a, name) >= 0 for name in ("size", "position", "light", "purpose")):
        p.error("a threshold can't be negative")
    if missing := [str(c) for c in a.checkpoints if not c.is_file()]:
        p.error(f"no such file: {', '.join(missing)}. Trained weights are not in git: scripts/train.py writes them "
                "into checkpoints/")
    if len({c.stem for c in a.checkpoints}) < len(a.checkpoints):
        p.error("the pictures are named after the checkpoints, so two files can't have the same name")
    return a


def main() -> None:
    a = parse()
    nets = {path.stem: load_checkpoint(path) for path in a.checkpoints}
    if judges := [name for name, net in nets.items() if isinstance(net, Judge)]:
        raise SystemExit(f"{', '.join(judges)} is the ruler of the tolerance test and makes no pictures")
    t = transfer_set(make_worlds(WORLDS, UNSEEN_WORLDS), 1, PER_PURPOSE, a.seed, a.source, a.world)
    target = int(t.target)
    limits = Tolerances(position=a.position, size=a.size, light=a.light, purpose=a.purpose)
    anything = Tolerances(position=float("inf"), size=float("inf"), light=float("inf"), purpose=a.purpose)

    image = t.image                                                         # 1. the picture
    seen = t.seen                                                           # 2. what is in it
    bank = t.bank[[target]]                                                 # 3. the target world, and only that one
    row = torch.tensor([0])                                                 #    its row in the bank
    plan = make_plan(seen, bank, row, limits, a.k)                          # 4. what to draw and where
    with torch.inference_mode():
        results = {name: network_transfer(net, detail=True)(image, seen, plan, bank) for name, net in nets.items()}

    purposes = [PURPOSES[i] for i in t.scenes.purpose[0].tolist()]
    present = seen.present[0]
    print(f"scene {a.seed}, drawn in world {int(t.scenes.world)}, sent to world {target}\n\n"
          f"1. image  {tuple(image.shape)}: the picture\n"
          f"2. seen   {int(present.sum())} objects: purpose, place, size and mask of each, and the light\n"
          f"3. bank   {tuple(bank.crop.shape[1:])}: the cut-outs of world {target}, and their purposes\n"
          f"4. plan   from 2, 3 and the options: size {a.size:g}, position {a.position:g}, light {a.light:g}, "
          f"purpose {a.purpose:g}, k {a.k}\n")
    print(describe(seen, plan, make_plan(seen, bank, row, anything, a.k), purposes))

    known, planned = zoomed(image[0]), zoomed(0.35 * image[0] + 0.65)
    before = box_sides(t.scenes.log_size, t.scenes.log_aspect)[0]
    for o in present.nonzero()[:, 0].tolist():
        draw_box(known, seen.bottom[0, o], before[o], COLOURS[o], purposes[o])
        draw_box(planned, plan.bottom[0, o], plan.sides[0, o], COLOURS[o], "stays" if plan.keep[0, o] else purposes[o])
    truth = render(counterpart(t, limits), t.worlds)[0]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), board([
        {"1. image": zoomed(image[0]), "2. seen": known, f"3. bank: world {target}": draw_bank(bank, plan, present),
         "4. plan": planned},
        {name: zoomed(out[0]) for name, out in results.items()} | {"true counterpart": zoomed(truth[0])}]))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
