"""Time and peak memory of a training step, adding one saving at a time."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXAMPLES = """examples:
  uv run scripts/benchmark_training.py                         # on the street pack, about three minutes
  uv run scripts/benchmark_training.py --toy --size 160        # without any download
"""
# Each row keeps the savings of the rows above it. The last one only applies when training starts from a checkpoint.
ROWS = ("plain PyTorch", "+ channels-last layout", "+ bfloat16", "+ masks at 128 points per object",
        "+ freed memory kept for reuse", "+ backbone frozen")


def measure(row: int, args) -> None:
    """Runs in its own process, so that the peak memory belongs to this row alone. Prints one line."""
    import torch
    from stwm_utils.training import keep_freed_memory

    from worldswap.data import Augment, Pack, SizeSchedule, TrainBatches
    from worldswap.losses import LossWeights
    from worldswap.model import Segmenter
    from worldswap.synthetic import toy_streets
    from worldswap.tracking import peak_memory_gb
    from worldswap.training import Step, make_optimizer

    if row >= 4:
        keep_freed_memory()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    pack = toy_streets(Path("cache/toy/benchmark"), 64, 1) if args.toy else Pack(args.data, 1000)
    data = TrainBatches(pack, args.batch, SizeSchedule([args.size], [1.], args.steps), Augment(), 0, 0.05, args.steps)
    batches = [data[s] for s in range(args.steps)]
    layout = torch.channels_last if row >= 1 else torch.contiguous_format
    for b in batches:
        b.images = b.images.contiguous(memory_format=layout)
    model = Segmenter(len(pack.names), class_width=80).to(memory_format=layout)
    base = peak_memory_gb()
    step = Step(model, make_optimizer(model, 1e-4, .01), LossWeights(points=128 if row >= 3 else 0), torch.device("cpu"),
                torch.bfloat16 if row >= 2 else None, 10.)
    times = []
    for b in batches:
        start = time.perf_counter()
        step([b], 1e-4, freeze_backbone=row >= 5)
        times.append(time.perf_counter() - start)
    times = sorted(times[2:])                       # the first two warm up kernels and allocator
    print(f"{ROWS[row]:36s} {times[len(times) // 2]:6.2f} s/step  ({times[0]:.2f} to {times[-1]:.2f})  "
          f"{args.batch / times[len(times) // 2]:6.1f} images/s  {peak_memory_gb() - base:5.2f} GB above {base:.2f} GB", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("the step")
    g.add_argument("--size", type=int, default=416, help="image side, px (default: 416)")
    g.add_argument("--batch", type=int, default=16, help="images per step (default: 16)")
    g.add_argument("--steps", type=int, default=9, help="steps per row; the first two are not counted (default: 9)")
    g.add_argument("--threads", type=int, default=0, help="CPU threads; 0 = one per core (default: 0)")
    g = p.add_argument_group("data")
    g.add_argument("--data", type=Path, default=Path("../datasets/street/train"), help="pack to read (default: ../datasets/street/train)")
    g.add_argument("--toy", action="store_true", help="draw toy streets instead (default: off)")
    p.add_argument("--row", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.row is not None:
        return measure(args.row, args)
    print(f"batch of {args.batch} at {args.size} px, median of {args.steps - 2} steps, one fresh process per row")
    for row in range(len(ROWS)):
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--row", str(row)], check=True)


if __name__ == "__main__":
    main()
