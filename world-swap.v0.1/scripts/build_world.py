"""Build a reference world, the sprites that replace things, from a recipe of photos and outlines."""

from __future__ import annotations

import argparse
import sys
import tomllib
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from worldswap.classes import CONCEPTS  # noqa: E402
from worldswap.grow import Foliage, grow_bush, grow_tree  # noqa: E402
from worldswap.sprites import Sprite, make_world, save_world  # noqa: E402

PHOTO_URL = "https://s3.amazonaws.com/images.cocodataset.org/train2017/{:012d}.jpg"
GROW = {"tree": grow_tree, "bush": grow_bush}
EXAMPLES = """examples:
  uv run scripts/build_world.py configs/worlds/forest.toml           # writes worlds/forest.npz and a picture of it
  uv run scripts/build_world.py configs/worlds/savanna.toml
"""


def read_photo(name: str, recipe: Path, cache: Path) -> np.ndarray:
    """uint8 BGR. name: "coco:<id>" (downloaded once into `cache`) or a path relative to the recipe."""
    path = recipe.parent / name
    if name.startswith("coco:"):
        path = cache / f"{int(name[5:]):012d}.jpg"
        if not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(PHOTO_URL.format(int(name[5:])), path)
    photo = cv2.imread(str(path))
    if photo is None:
        raise SystemExit(f"{recipe}: cannot read the photo {name}")
    return photo


def outline_mask(outline: list[list[float]], photo: np.ndarray) -> np.ndarray:
    """(H, W) bool from polygons given as flat lists x, y, x, y, ... in 0-1."""
    size, mask = photo.shape[1::-1], np.zeros(photo.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(p).reshape(-1, 2) * size - .5).astype(np.int32) for p in outline], 1)
    return mask > 0


def build(recipe: Path, cache: Path) -> list[Sprite]:
    with open(recipe, "rb") as f:
        r = tomllib.load(f)
    unknown = {part["concept"] for part in r.get("grow", []) + r.get("cutout", [])} - set(CONCEPTS)
    if unknown:
        raise SystemExit(f"{recipe}: give {', '.join(sorted(unknown))} a role in CONCEPTS (worldswap/classes.py) first")
    main = read_photo(r["main"]["photo"], recipe, cache)
    grown = []
    if r.get("grow"):
        foliage = Foliage(main, outline_mask(r["main"]["foliage"], main))
        wood = read_photo(r["bark"]["photo"], recipe, cache)
        x0, y0, x1, y1 = (np.array(r["bark"]["box"]) * np.tile(wood.shape[1::-1], 2)).astype(int)
        bark = np.vstack([wood[y0:y1, x0:x1], wood[y0:y1, x0:x1][::-1]])        # mirrored, so that it repeats without a seam
        for part in r["grow"]:
            shape = {k: v for k, v in part.items() if k not in ("concept", "kind", "count")}
            material = (foliage, bark) if part["kind"] == "tree" else (foliage,)
            grown += [(part["concept"], GROW[part["kind"]](*material, seed=s, **shape)) for s in range(part["count"])]
    cutouts = []
    for part in r.get("cutout", []):
        photo = read_photo(part["photo"], recipe, cache)
        cutouts.append((part["concept"], photo, outline_mask(part["outline"], photo)))
    return make_world(main, grown, cutouts)


def picture(world: list[Sprite], tile: int = 230) -> np.ndarray:
    """All sprites on grey, seven per row, with their concept."""
    tiles = []
    for s in world:
        scale = min((tile - 20) / s.image.shape[0], (tile - 5) / s.image.shape[1])
        small = cv2.resize(s.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
        canvas, (h, w), a = np.full((tile, tile, 3), 150, np.float32), small.shape[:2], small[..., 3:] / 255
        view = canvas[tile - 20 - h:tile - 20, :w]
        view[:] = view * (1 - a) + small[..., :3] * a
        canvas = canvas.astype(np.uint8)
        tiles.append(cv2.putText(canvas, s.concept, (4, tile - 5), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA))
    tiles += [np.full((tile, tile, 3), 150, np.uint8)] * (-len(tiles) % 7)
    return np.vstack([np.hstack(tiles[i:i + 7]) for i in range(0, len(tiles), 7)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EXAMPLES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recipe", type=Path, help="TOML file: photos, outlines and what to grow; see configs/worlds/")
    p.add_argument("--out", type=Path, help="world file to write (default: worlds/<recipe name>.npz)")
    p.add_argument("--cache", type=Path, default=Path("cache/photos"), help="downloaded photos are kept here (default: cache/photos)")
    args = p.parse_args()
    out = args.out or Path("worlds") / f"{args.recipe.stem}.npz"
    world = build(args.recipe, args.cache)
    save_world(world, out)
    cv2.imwrite(str(out.with_suffix(".jpg")), picture(world))
    print(f"{len(world)} sprites in {out} ({out.stat().st_size / 1e6:.1f} MB), shown in {out.with_suffix('.jpg')}")


if __name__ == "__main__":
    main()
