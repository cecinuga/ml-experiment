"""Score painters on objects of kinds they never saw and of familiar kinds, next to simpler ways."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from stwm_utils.data import read_image, to_uint8, write_image
from stwm_utils.scripting import grid_image
from stwm_utils.tracking import Run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graft.evaluate import Judge, all_ways, covered, partners  # noqa: E402
from graft.features import Features  # noqa: E402
from graft.objects import find_object  # noqa: E402
from graft.training import load_painter  # noqa: E402
from graft.transfer import PIECES, CutOut, cut_out  # noqa: E402

SCORES = ("lines", "colour", "texture", "seams")
START, SLOW = "A as it is", "slow way"
DESCRIPTION = """Every object takes the look of an object of another kind. **lines**: A's lines are still there, 1 = \
all, 0 = chance. **colour**, **texture**: share of the distance from A to B that is covered. **seams**: 1 = none. No \
neural network judges."""
EXAMPLES = """examples:
  uv run scripts/evaluate.py checkpoints/painter-seed0.pt --pairs 8 --slow 0          # a quick look
  uv run scripts/evaluate.py checkpoints/painter-seed*.pt --bfloat16                  # the table of the README
  uv run scripts/evaluate.py checkpoints/painter-seed0.pt --part look --sheet 10      # its figure"""


def read_part(folder: Path) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """The kinds and the (photo, outline) of every object of a folder of scripts/get_dataset.py."""
    files = sorted(f for f in folder.glob("*.jpg") if f.with_suffix(".png").exists())
    if len(files) < 2:
        raise SystemExit(f"no photos with outlines in {folder}. scripts/get_dataset.py downloads them")
    return ([f.stem.rsplit("_", 1)[0] for f in files],
            [(read_image(f), read_image(f.with_suffix(".png")).max(2) > 127) for f in files])


def overlap(found: np.ndarray, truth: np.ndarray) -> float:
    """Intersection over union of two outlines."""
    return float((found & truth).sum() / max((found | truth).sum(), 1))


def summary(rows: list[dict], start: list[dict]) -> dict[str, tuple[float, float]]:
    """{score: (value, standard error)} of one way. start: the rows of the untouched A for the same pairs."""
    out = {}
    for score in SCORES:
        values, before = (np.array([r[score] for r in part]) for part in (rows, start))
        is_distance = score in ("colour", "texture")
        out[score] = covered(values, before) if is_distance else (values.mean(), values.std() / len(values) ** 0.5)
    return out


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+", help="painters to score: files written by scripts/train.py")
    g = p.add_argument_group("the pairs")
    g.add_argument("--dataset", type=Path, default=ROOT / "dataset", metavar="FOLDER", help="where scripts/get_dataset.py "
                   "put the photos. Default: dataset/ of this project")
    g.add_argument("--part", dest="parts", action="append", metavar="NAME", help="folder of the dataset to score "
                   "(repeatable). Default: test/new and test/familiar")
    g.add_argument("--pairs", type=int, default=0, metavar="N", help="only the first N pairs of each part, 0 = all. "
                   "Default: %(default)s")
    g = p.add_argument_group("how")
    g.add_argument("--slow", type=int, default=24, metavar="N", help="pairs of each part that the slow way does too, "
                   "at 10 to 60 seconds each. Default: %(default)s")
    g.add_argument("--pieces", type=int, default=PIECES, metavar="N", help="size of the pieces of B, in cells. "
                   "Default: %(default)s")
    g.add_argument("--size", type=int, default=256, metavar="PX", help="side of the squares. Default: %(default)s")
    g.add_argument("--find", action="store_true", help="also look for every object without its outline, and compare. "
                   "Default: off")
    g.add_argument("--bfloat16", action="store_true", help="half precision: faster on CPUs with AMX. Default: off")
    g = p.add_argument_group("output")
    g.add_argument("--out", type=Path, default=Path("outputs/evaluate"), metavar="FOLDER", help="a table with every "
                   "pair (scores.csv) and the sheets. Default: %(default)s")
    g.add_argument("--sheet", type=int, default=12, metavar="N", help="pairs of each part to draw. Default: %(default)s")
    g.add_argument("--tracking-uri", default="", metavar="URI", help="MLflow store. Default: MLFLOW_TRACKING_URI if "
                   "set, else ../mlruns/mlflow.db")
    a = p.parse_args()
    for file in a.checkpoints:
        if not file.is_file():
            p.error(f"no such file: {file}")
    return a


def score_part(a: argparse.Namespace, part: str, features: Features, painters: dict) -> tuple[list[dict], dict, list]:
    """(one row per pair and way with its distances to B, seconds per pair of the two ways that count, rows of the sheet)."""
    kinds, objects = read_part(a.dataset / part)
    rows, seconds, sheet = [], defaultdict(list), []
    cuts: list[CutOut] = [cut_out(photo, mask, a.size) for photo, mask in objects]
    pairs = list(enumerate(partners(kinds)))
    pairs = [pairs[i] for i in np.random.default_rng(0).permutation(len(pairs))]    # so that the first N are mixed
    for number, (i, j) in enumerate(pairs[:a.pairs or None]):
        try:
            judge = Judge(cuts[i], cuts[j])
            ways, times = all_ways(features, painters, cuts[i], cuts[j], a.pieces, slow=number < a.slow)
        except ValueError as e:                 # too thin an object: said, not hidden
            print(f"{part}: left out {kinds[i]} <- {kinds[j]}, {e}")
            continue
        for name, picture in ways.items():
            rows.append({"part": part, "pair": number, "a": kinds[i], "b": kinds[j], "way": name} | judge(picture))
        for name, value in times.items():
            seconds[name].append(value)
        if len(sheet) < a.sheet:
            sheet.append([to_uint8(cuts[i].photo[0]), to_uint8(cuts[j].photo[0]), *list(ways.values())[1:]])
    return rows, seconds, sheet


def report(rows: list[dict], part: str) -> dict[str, float]:
    """Print the table of a part, and one of the pairs that the slow way did too. Returns {"way/score": value}, of all
    the pairs that a way did."""
    rows, values = [r for r in rows if r["part"] == part], {}
    few = {r["pair"] for r in rows if r["way"] == SLOW}
    everything = {r["pair"] for r in rows}
    tables = {"the pairs of the slow way": few, "all pairs": everything}
    for title, wanted in tables.items():
        if not wanted or title != "all pairs" and wanted == everything:
            continue
        print(f"\n{part}, {title}: {len(wanted)}\n{'':28}" + "".join(f"{s:>16}" for s in SCORES))
        by_way = {way: [r for r in rows if r["way"] == way and r["pair"] in wanted] for way in
                  dict.fromkeys(r["way"] for r in rows)}
        for way, mine in by_way.items():
            if len(mine) == len(wanted):
                scores = summary(mine, by_way[START])
                print(f"{way:28}" + "".join(f"{v:9.3f} ±{e:.3f}" for v, e in scores.values()))
                values |= {f"{way}/{name}": float(v) for name, (v, _) in scores.items()}
    return values


def main() -> None:
    a = parse()
    features = Features(bfloat16=a.bfloat16)
    painters = {f"painter {f.stem.removeprefix('painter-')}": load_painter(f, a.bfloat16)[0] for f in a.checkpoints}
    all_rows = []
    settings = {"evaluate": {k: str(v) for k, v in vars(a).items()}}
    with Run(a.tracking_uri, "evaluate-painters", "semantic-image-morphing", settings, DESCRIPTION,
             tags=["graft", "evaluate"]) as run:
        for part in a.parts or ["test/new", "test/familiar"]:
            rows, seconds, sheet = score_part(a, part, features, painters)
            all_rows += rows
            means = report(rows, part)
            print("seconds per pair, median: " + ", ".join(f"{n} {np.median(v):.1f}" for n, v in seconds.items()))
            run.log({f"{part}/{name.replace(',', '')}": value for name, value in means.items()})
            if a.find:
                _, objects = read_part(a.dataset / part)
                found = [overlap(find_object(features, photo), mask) for photo, mask in objects]
                right = float(np.mean([v > 0.7 for v in found]))
                print(f"objects found without their outline: overlap {np.mean(found):.2f}, above 0.7 for {right:.0%}")
                run.log({f"{part}/found": right})
            if sheet:
                picture = grid_image([line + [np.full_like(line[0], 255)] * (max(map(len, sheet)) - len(line))
                                      for line in sheet])
                write_image(a.out / f"{part.replace('/', '-')}.jpg", picture)
                run.log_image(part.replace("/", "-"), picture)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nwrote {a.out}: scores.csv and the sheets. Their columns: A, B, "
          + ", ".join(list(dict.fromkeys(r["way"] for r in all_rows))[1:]))


if __name__ == "__main__":
    main()
