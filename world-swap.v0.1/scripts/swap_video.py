"""Replace every object of a video by its counterpart in a reference world."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXAMPLES = """examples:
  uv run scripts/swap_video.py street.mp4                                       # with the forest and your trained weights
  uv run scripts/swap_video.py street.mp4 --world worlds/savanna.npz --side-by-side
  uv run scripts/swap_video.py drive.mp4 --moving-camera --swap car=rock --swap "street lamp=tree"
  uv run scripts/swap_video.py street.mp4 --weights checkpoints/yolov8n-seg.pt  # published COCO weights: no lamps, poles, signs
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path, help="input video")
    g = p.add_argument_group("models")
    g.add_argument("--weights", type=Path, default=Path("checkpoints/street-finetune/best.pt"), help="segmenter (default: checkpoints/street-finetune/best.pt)")
    g.add_argument("--world", type=Path, default=Path("worlds/forest.npz"), help="from scripts/build_world.py (default: worlds/forest.npz)")
    g = p.add_argument_group("replacement")
    g.add_argument("--swap", action="append", default=[], metavar="CLASS=CONCEPT", help="decide one pair by hand; can be repeated")
    g.add_argument("--moving-camera", action="store_true", help="follow the camera, for hand-held or driving videos (default: off)")
    g.add_argument("--tint", type=float, default=0., help="0-1: move the whole picture towards the light of the world (default: 0)")
    g = p.add_argument_group("segmenter")
    g.add_argument("--start-score", action="append", default=[], metavar="CLASS=X", help="score from which a detection may start an "
                   "object of that class, or X alone for every class; can be repeated (default: measured during the training)")
    g.add_argument("--size", type=int, default=640, help="long side of the frame the segmenter sees, px (default: 640)")
    g = p.add_argument_group("output")
    g.add_argument("--out", type=Path, help="video to write (default: outputs/<name>-<world>.mp4)")
    g.add_argument("--side-by-side", action="store_true", help="original on the left (default: off)")
    g.add_argument("--start", type=int, default=0, help="first frame (default: 0)")
    g.add_argument("--frames", type=int, default=0, help="how many; 0 = to the end (default: 0)")
    args = p.parse_args()

    import cv2
    import numpy as np

    from worldswap.checkpoint import load_start_scores
    from worldswap.runtime import WorldSwap
    from worldswap.segment import VideoSegmenter
    from worldswap.sprites import load_world

    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened():
        p.error(f"cannot open {args.video}")
    video.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    fps = video.get(cv2.CAP_PROP_FPS) or 30.
    segment, world = VideoSegmenter(args.weights, args.size), load_world(args.world)
    by_hand = dict(pair.split("=", 1) for pair in args.swap)
    for name, concept in by_hand.items():
        if name not in segment.names or concept not in {s.concept for s in world}:
            p.error(f"--swap {name}={concept}: classes are {', '.join(segment.names)}; concepts are {', '.join(sorted({s.concept for s in world}))}")
    start = load_start_scores(args.weights)
    for setting in args.start_score:
        name, _, value = setting.rpartition("=")
        if name and name not in segment.names:
            p.error(f"--start-score {setting}: classes are {', '.join(segment.names)}")
        start |= dict.fromkeys([name] if name else segment.names, float(value))
    swap = WorldSwap(world, segment.names, fps, by_hand, args.moving_camera, tint=args.tint, start_scores=start)
    out = args.out or Path("outputs") / f"{args.video.stem}-{args.world.stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, laps = None, []
    while not args.frames or len(laps) < args.frames:
        ok, frame = video.read()
        if not ok:
            break
        start = time.perf_counter()
        instances = segment(frame)
        segmented = time.perf_counter()
        new = swap(frame, instances)
        laps.append({"segment": (segmented - start) * 1e3, **swap.milliseconds, "whole frame": (time.perf_counter() - start) * 1e3})
        shown = np.hstack([frame, new]) if args.side_by_side else new
        writer = writer or cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, shown.shape[1::-1])
        writer.write(shown)
    if writer is None:
        p.error(f"no frame to read in {args.video} from frame {args.start}")
    writer.release()
    print(f"{len(laps)} frames in {out}")
    for name in laps[0]:
        ms = [lap[name] for lap in laps[5:] or laps]            # the first frames also warm the caches up
        print(f"  {name:18s} median {np.median(ms):6.1f} ms   95% below {np.percentile(ms, 95):6.1f} ms")
    pairs = sorted({f"{t.name} -> {t.fit.sprite.concept}" for t in swap.objects.shown})
    print(f"  in the last frame: {', '.join(pairs) or 'no object'}")


if __name__ == "__main__":
    main()
