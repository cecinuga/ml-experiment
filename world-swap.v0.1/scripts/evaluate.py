"""Score a trained segmenter on labelled photos, class by class, and draw what it finds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXAMPLES = """examples:
  uv run scripts/evaluate.py checkpoints/street/best.pt
  uv run scripts/evaluate.py checkpoints/street/best.pt --size 640 --picture outputs/found.jpg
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
    g.add_argument("--picture", type=Path, help="also draw eight photos, labels above and detections below (default: none)")
    args = p.parse_args()

    import cv2
    import numpy as np

    from worldswap.checkpoint import load_weights
    from worldswap.data import Pack
    from worldswap.device import pick_device, pick_precision
    from worldswap.evaluate import busy_photos, mask_ap, preview
    from worldswap.model import Segmenter
    from worldswap.segment import load_any

    pack, device = Pack(args.data, args.limit), pick_device("auto")
    model, names = load_any(args.weights)
    if names != pack.names:                                 # published weights: keep the rows of the classes both know
        model = Segmenter(len(pack.names), class_width=80)
        print(load_weights(model, args.weights, pack.names))
    dtype = pick_precision("auto", model.to(device), device, (4, 3, args.size // 32 * 32, args.size // 32 * 32), training=False)
    scores = mask_ap(model, pack, args.size, args.batch, args.confidence, device, dtype)
    objects = np.bincount(pack.cls[:pack.objects[len(pack)]], minlength=len(pack.names))
    print(f"{len(pack)} photos at {args.size} px: mask AP {scores['ap']:.3f}, AP50 {scores['ap50']:.3f}\n\n{'class':18s} AP50  objects")
    for name, count in zip(pack.names, objects):
        if f"ap50/{name}" in scores:
            print(f"{name:18s} {scores[f'ap50/{name}']:.3f} {count:7d}")
    if args.picture:
        args.picture.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.picture), preview(model, pack, busy_photos(pack, 8), args.size, device, dtype)[..., ::-1])
        print(f"\ndrawn in {args.picture}")


if __name__ == "__main__":
    main()
