"""Draw a contact sheet of what the network is trained on: photos with their masks, whole or as augmented mosaics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXAMPLES = """examples:
  uv run scripts/show_data.py                                       # 12 training canvases, as the network sees them
  uv run scripts/show_data.py --whole --class "street lamp"         # 12 whole photos that show street lamps
  uv run scripts/show_data.py --data ../datasets/street/val --whole --out outputs/val.jpg
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("what to draw")
    g.add_argument("--data", type=Path, default=Path("../datasets/street/train"), help="pack to read (default: ../datasets/street/train)")
    g.add_argument("--whole", action="store_true", help="whole photos instead of augmented mosaics (default: off)")
    g.add_argument("--class", dest="name", help="only photos that show this class; implies --whole (default: any)")
    g.add_argument("--count", type=int, default=12, help="how many (default: 12)")
    g.add_argument("--size", type=int, default=416, help="side of each picture, px (default: 416)")
    g.add_argument("--seed", type=int, default=0, help="which ones (default: 0)")
    p.add_argument("--out", type=Path, default=Path("outputs/data.jpg"), help="image to write (default: outputs/data.jpg)")
    args = p.parse_args()

    import cv2
    import numpy as np

    from worldswap.data import Augment, Pack, SizeSchedule, TrainBatches, eval_batches
    from worldswap.evaluate import contact_sheet, draw

    pack = Pack(args.data)
    if args.name and args.name not in pack.names:
        p.error(f"--class {args.name!r} is not one of: {', '.join(pack.names)}")
    if args.whole or args.name:
        photos = np.arange(len(pack))
        if args.name:
            photos = np.array([i for i in photos if pack.names.index(args.name) in pack.object_classes(i)])
        photos = np.random.default_rng(args.seed).choice(photos, min(args.count, len(photos)), replace=False)
        batches = [next(eval_batches(pack, args.size, 1, np.array([i]))) for i in photos]
    else:
        batches = [TrainBatches(pack, args.count, SizeSchedule([args.size], [1.], 1), Augment(), args.seed, .05, 1)[0]]
    tiles = []
    for b in batches:
        for n, image in enumerate(b.images.permute(0, 2, 3, 1).numpy()):
            mine = (b.photo == n).numpy()
            masks = b.maps[n].numpy()[None] == b.slot.numpy()[mine][:, None, None]
            tiles.append(draw(image, masks, b.labels.numpy()[mine], b.boxes.numpy()[mine], pack.names))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), contact_sheet(tiles, args.size)[..., ::-1])
    print(f"{len(pack)} photos in {args.data}; {len(tiles)} drawn in {args.out}")


if __name__ == "__main__":
    main()
