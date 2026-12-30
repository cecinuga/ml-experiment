"""Check each claim of the document on photos that no network was trained on, and print one table per claim."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wtm import evaluate as ev  # noqa: E402
from wtm.data import Photos, load_photos  # noqa: E402
from wtm.pipeline import Options, match, redraw  # noqa: E402
from wtm.pretrained import Appearance, Autoencoder, half_precision  # noqa: E402
from wtm.purpose import Purpose  # noqa: E402
from wtm.store import World, build_worlds  # noqa: E402
from wtm.training import Networks, load_checkpoint  # noqa: E402

GIVEAWAYS = Path(__file__).resolve().parents[2] / "world-transfer-model/configs/worlds.toml"
Report = Callable[[str, dict[str, dict[str, float]]], None]     # takes a title and {row: {column: value}}
BETAS = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6)
EXAMPLES = """examples:
  uv run scripts/evaluate.py checkpoints/wtm-seed0.pt                        # on the validation photos
  uv run scripts/evaluate.py checkpoints/wtm-seed0.pt --split test           # once, at the end
  uv run scripts/evaluate.py checkpoints/wtm*.pt --only rebuild obey         # compare networks"""


def table(title: str, rows: dict[str, dict[str, float]]) -> None:
    """Print {row: {column: value}} as Markdown."""
    columns = list(dict.fromkeys(c for row in rows.values() for c in row))
    print(f"\n### {title}\n\n| | {' | '.join(columns)} |\n|---|{'---:|' * len(columns)}")
    for name, row in rows.items():
        print(f"| {name} | {' | '.join(f'{row[c]:.3f}' if c in row else '' for c in columns)} |")
    sys.stdout.flush()


def spread(items: list[int], n: int) -> list[int]:
    """n of the items, evenly spaced: some of every world."""
    return items if n < 0 or len(items) <= n else [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


def check_matching(photos: Photos, store: Photos, purpose: Purpose, report: Report) -> None:
    """Same job in another world: by purpose, by looks alone, and by luck."""
    region = photos.entities.region.numpy()
    ours, theirs = purpose(photos.entities), purpose(store.entities)
    looks, their_looks = (F.normalize(x.entities.look.float(), dim=1) for x in (photos, store))
    by_purpose, luck = ev.matching(photos, ours, store, theirs)
    by_looks, _ = ev.matching(photos, looks, store, their_looks)
    rows = {name: {"all": np.nanmean(hits), "objects": np.nanmean(hits[~region]), "regions": np.nanmean(hits[region])}
            for name, hits in (("purpose", by_purpose), ("looks alone", by_looks), ("random pick", luck))}
    gain, low, high = ev.paired_gain(by_purpose, by_looks, photos.entities.scene)
    report("Matching: best match has the same job", rows | {"purpose - looks": {"all": gain, "95% from": low, "to": high}})
    new = [i for i, w in enumerate(photos.worlds) if w not in store.worlds]
    if new:
        by_purpose, luck = ev.matching(photos, ours, photos, ours)
        by_looks, _ = ev.matching(photos, looks, photos, looks)
        report("Matching in worlds never trained on",
               {name: {photos.worlds[i]: np.nanmean(hits[:, i]) for i in new}
                for name, hits in (("purpose", by_purpose), ("looks alone", by_looks), ("random pick", luck))})


def check_selection(photos: Photos, store: Photos, net: Networks, worlds: dict[str, World], report: Report) -> None:
    """What choosing together changes, for growing beta; and how often the beam search finds the true best."""
    purpose = net.purpose(photos.entities)
    mine = [s for s, w in enumerate(photos.world.tolist()) if photos.worlds[w] in worlds]
    report("Joint selection", {f"beta {b:g}": ev.selection(photos, purpose, worlds, store, Options(beta=b), mine)
                               for b in BETAS})
    report("The beam search finds the best of all combinations (k = 4)",
           {f"beam {b}": {"share": ev.exactness(photos, purpose, worlds, Options(k=4, beam=b), mine)} for b in (1, 8, 32)})


def check_drawings(checkpoints: list[Path], only: list[str], photos: Photos, scenes: list[int], worlds: dict[str, World],
                   report: Report) -> None:
    """The claims about pictures, for every checkpoint, and the time of the first one."""
    autoencoder, look = Autoencoder(half=half_precision("auto", torch.device("cpu"))), Appearance()
    nets = {path.stem: load_checkpoint(path) for path in checkpoints}
    first, cfg = next(iter(nets.values()))
    # the network that changes nothing: geometry without light
    nets = {"untrained": Networks(cfg.model).eval()} | {name: net for name, (net, _) in nets.items()}
    purpose = first.purpose(photos.entities)
    if "rebuild" in only:
        for damage, name in ((0, "whole"), (1, "damaged")):
            report(f"Rebuild: colour error, {name} cut-outs",
                   {k: ev.rebuild(net, autoencoder, photos, scenes, damage) for k, net in nets.items()})
    if "obey" in only:
        report("In another world: light, pose, arrival",
               {k: ev.obey(net, autoencoder, photos, scenes, purpose, worlds, Options(), look) for k, net in nets.items()})
        new = {k: v for k, v in build_worlds(photos, first.purpose).items() if k not in worlds}
        if new:
            report("In a world never trained on",
                   {k: ev.obey(net, autoencoder, photos, scenes, purpose, new, Options(), look, worlds | new)
                    for k, net in nets.items()})
    if "speed" in only:
        report("Milliseconds for a photo, median", {"": speed(first, autoencoder, photos, scenes, worlds)})


def speed(net: Networks, autoencoder: Autoencoder, photos: Photos, scenes: list[int],
          worlds: dict[str, World]) -> dict[str, float]:
    """Median time of the steps of inference, once the entities are cut out and looked at."""
    took: dict[str, list[float]] = {}

    def clock(name: str, step: Callable) -> object:
        began = time.perf_counter()
        out = step()
        took.setdefault(name, []).append(1000 * (time.perf_counter() - began))
        return out

    world = next(iter(worlds.values()))
    for s in scenes:
        e, cut = photos.scene(s)
        choice = clock("match", lambda: match(net.purpose(e), e.region, world, Options()))
        for how in ("pixels", "latent"):
            clock(f"redraw, stacked as {how}", lambda: redraw(net, autoencoder, e, cut.labels, world.pick(choice.chosen),
                                                              recompose=how))
    return {k: float(np.median(v)) for k, v in took.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+", help="written by train.py")
    claims = ["matching", "selection", "prompts", "rebuild", "obey", "speed"]
    p.add_argument("--only", nargs="+", choices=claims, default=claims, metavar="CLAIM",
                   help=f"some of {', '.join(claims)} (default: all)")
    p.add_argument("--split", default="val", choices=["val", "test"], help="photos to check on (default: %(default)s)")
    p.add_argument("--scenes", type=int, default=24, help="how many of them to draw, -1 = all (default: %(default)s)")
    p.add_argument("--data", help="the dataset (default: the one of the checkpoint)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = all cores (default: %(default)s)")
    p.add_argument("--out", type=Path, help="write the numbers to this JSON file too")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    results: dict[str, dict] = {}

    def report(title: str, rows: dict[str, dict[str, float]]) -> None:
        results[title] = {name: {k: float(v) for k, v in row.items()} for name, row in rows.items()}
        table(title, rows)

    net, cfg = load_checkpoint(a.checkpoints[0])
    cfg.data.dir = a.data or cfg.data.dir
    store = load_photos(cfg.data, "train", cfg.data.train_scenes)
    photos = load_photos(cfg.data, a.split, cfg.data.val_scenes if a.split == "val" else -1)
    worlds = build_worlds(store, net.purpose)
    scenes = [s for s in ev.full_scenes(photos) if photos.worlds[photos.world[s]] in worlds]
    print(f"{a.split}: {len(photos.lines)} photos, {len(photos.entities)} entities, {len(scenes)} scenes with a region "
          f"and two objects; worlds: {', '.join(worlds)}")
    if "matching" in a.only:
        check_matching(photos, store, net.purpose, report)
    if "selection" in a.only:
        check_selection(photos, store, net, worlds, report)
    if "prompts" in a.only:
        words = {w: t["words"] for w, t in tomllib.loads(GIVEAWAYS.read_text("utf-8")).items()}
        report("A prompt finds its world", {"share": ev.prompts(photos, worlds, words)} | {"luck": {"picture": 1 / len(worlds)}})
    if {"rebuild", "obey", "speed"} & set(a.only):
        check_drawings(a.checkpoints, a.only, photos, spread(scenes, a.scenes), worlds, report)
    print(f"\npeak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
