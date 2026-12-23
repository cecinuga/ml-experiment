"""Score a trained segmenter on labelled photos, class by class, and draw what it finds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXAMPLES = """examples:
  uv run scripts/evaluate.py checkpoints/street-finetune/best.pt --picture outputs/found.jpg
  uv run scripts/evaluate.py checkpoints/street-finetune/best.pt --size 640 --store    # thresholds for swap_video.py
  uv run scripts/evaluate.py checkpoints/yolov8n-seg.pt         # the published COCO weights, on the classes they share
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", type=Path, help="best.pt of a run, or a published yolov8*-seg.pt of the same size")
    g = p.add_argument_group("data")
    g.add_argument("--data", type=Path, default=Path("../datasets/street/val"), help="pack of photos (default: ../datasets/street/val)")
    g.add_argument("--limit", type=int, default=0, help="only the first photos; 0 = all (default: 0)")
    g = p.add_argument_group("scoring")
    g.add_argument("--size", type=int, default=416, help="long side of the photos, px (default: 416)")
    g.add_argument("--batch", type=int, default=16, help="photos at a time (default: 16)")
    g.add_argument("--confidence", type=float, default=.01, help="least score of a detection (default: 0.01)")
    g.add_argument("--store", action="store_true", help="keep the start scores measured here in the checkpoint, for swap_video.py; "
                   "the training stores those of its own evaluation size (default: off)")
    g.add_argument("--picture", type=Path, help="also draw eight photos, labels above and detections below (default: none)")
    args = p.parse_args()

    import cv2
    import numpy as np
    import torch
    from stwm_utils.training import save_ckpt

    from worldswap.checkpoint import load_weights
    from worldswap.data import Pack
    from worldswap.device import pick_device, pick_precision
    from worldswap.evaluate import busy_photos, preview, score, summary
    from worldswap.model import Segmenter
    from worldswap.segment import load_any

    pack, device = Pack(args.data, args.limit), pick_device("auto")
    model, names = load_any(args.weights)
    if names != pack.names and args.store:
        p.error("--store needs a checkpoint of this project: published weights have no place for the scores")
    if names != pack.names:                                 # published weights: keep the rows of the classes both know
        model = Segmenter(len(pack.names), class_width=80)
        print(load_weights(model, args.weights, pack.names))
    dtype = pick_precision("auto", model.to(device), device, (4, 3, args.size // 32 * 32, args.size // 32 * 32), training=False)
    result = score(model, pack, args.size, args.batch, args.confidence, device, dtype)
    scores, start = summary(result, pack.names), result.start_scores()
    objects = np.bincount(pack.cls[:pack.objects[len(pack)]], minlength=len(pack.names))
    print(f"{len(pack)} photos at {args.size} px: mask AP {scores['ap']:.3f}, AP50 {scores['ap50']:.3f}\n\n{'class':18s} AP50  objects  start score")
    for name, count, needed in zip(pack.names, objects, start):
        if f"ap50/{name}" in scores:
            print(f"{name:18s} {scores[f'ap50/{name}']:.3f} {count:7d}  {needed:11.2f}")
    if args.store:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        save_ckpt(args.weights, state | {"start_scores": start.tolist()})
        print(f"\nstart scores stored in {args.weights}")
    if args.picture:
        args.picture.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.picture), preview(model, pack, busy_photos(pack, 8), args.size, device, dtype)[..., ::-1])
        print(f"\ndrawn in {args.picture}")


if __name__ == "__main__":
    main()
