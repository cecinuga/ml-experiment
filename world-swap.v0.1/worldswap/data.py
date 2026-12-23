"""Street photos and their masks, stored small and turned into training batches cheaply.

Three choices keep this stage light on a desktop CPU:

- **Packed JPEGs, at two sizes.** All photos sit in one file next to an index of plain arrays, read through
  a memory map. Decoded, 12,000 photos would take 11 GB; the pack takes 1.2. Decoding is most of the work of
  a batch and its cost follows the bytes, so a half-size copy serves every tile shown at half size or less.
- **Masks stay polygons** until the last moment. Moving a polygon is moving its corners: no mask is ever
  warped, and a batch carries one uint8 map per photo ("which object is here", at the prototypes' stride)
  instead of one map per object.
- **A batch is a pure function of (seed, step)**, written straight into its final uint8 arrays. Nothing is
  collated or copied, and a resumed run sees exactly the batches it would have seen.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import PROTO_STRIDE, STRIDES

PAD = 114               # grey of the empty parts of a canvas
MAX_OBJECTS = 255       # per canvas: the instance map is uint8 and 0 means background


# ---------------------------------------------------------------------------------- the pack


@dataclass
class Photo:
    """Labels of one photo, in pixels. checked[c]: the photo was searched for class c, so "none" is an answer."""

    id: int
    size: tuple[int, int]                                   # height, width
    checked: np.ndarray                                     # (C,) bool
    objects: list[tuple[int, list[np.ndarray]]] = field(default_factory=list)      # class, rings of (n, 2) x, y
    ignore: list[tuple[int, float, float, float, float]] = field(default_factory=list)  # class, x0, y0, x1, y1


def encode(image: np.ndarray, quality: int = 85) -> tuple[bytes, bytes]:
    """JPEG of a uint8 BGR photo, and of its half-size copy."""
    half = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    return tuple(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes() for v in (image, half))


class PackWriter:
    """Writes `photos.bin` (JPEGs back to back) and `index.npz` (flat arrays, coordinates in 0-1)."""

    def __init__(self, folder: Path, names: tuple[str, ...]):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.names, self.bytes = folder, names, 0
        self.file = open(folder / "photos.bin", "wb")
        self.cols: dict[str, list] = {k: [] for k in ("id", "size", "checked", "offset", "object_of", "cls", "ring_of",
                                                      "ring_len", "points", "ignore_of", "ignore_cls", "ignore_box")}

    def add(self, photo: Photo, jpegs: tuple[bytes, bytes], stored: tuple[int, int]) -> None:
        """jpegs: from `encode`. stored: height and width of the first, which may be smaller than the labelled photo."""
        c, p, scale = self.cols, len(self.cols["id"]), np.array(photo.size[::-1], np.float32)
        c["id"].append(photo.id), c["size"].append(stored)
        c["checked"].append(photo.checked)
        for cls, rings in photo.objects:
            for ring in rings:
                c["ring_of"].append(len(c["cls"])), c["ring_len"].append(len(ring))
                c["points"].append(np.clip(ring / scale, 0, 1).astype(np.float32))
            c["object_of"].append(p), c["cls"].append(cls)
        for cls, *box in photo.ignore:
            c["ignore_of"].append(p), c["ignore_cls"].append(cls), c["ignore_box"].append(np.array(box) / np.tile(scale, 2))
        for jpeg in jpegs:
            c["offset"].append(self.bytes)
            self.file.write(jpeg)
            self.bytes += len(jpeg)

    def __enter__(self) -> "PackWriter":
        return self

    def __exit__(self, kind, *_) -> None:
        self.file.close()
        if kind is not None:                                # a half-written pack must not look complete
            return
        c, n = self.cols, len(self.cols["id"])
        starts = lambda of, count: np.searchsorted(np.asarray(of, np.int64), np.arange(count + 1))
        np.savez(self.folder / "index.npz", names=np.array(self.names), id=np.array(c["id"], np.int64),
                 size=np.array(c["size"], np.int32).reshape(n, 2), checked=np.array(c["checked"], bool).reshape(n, -1),
                 offset=np.array([*c["offset"], self.bytes], np.int64),
                 objects=starts(c["object_of"], n), cls=np.array(c["cls"], np.uint8),
                 rings=starts(c["ring_of"], len(c["cls"])), corners=np.cumsum([0, *c["ring_len"]], dtype=np.int64),
                 points=np.concatenate(c["points"]) if c["points"] else np.zeros((0, 2), np.float32),
                 ignores=starts(c["ignore_of"], n), ignore_cls=np.array(c["ignore_cls"], np.uint8),
                 ignore_box=np.array(c["ignore_box"], np.float32).reshape(-1, 4))


class Pack:
    """Read side. `limit` keeps the first photos only (0 = all)."""

    def __init__(self, folder: str | Path, limit: int = 0):
        folder = Path(folder)
        if not (folder / "index.npz").exists():
            raise SystemExit(f"No data in {folder}. Run scripts/get_street_data.py, or point data.train and data.val at a pack.")
        with np.load(folder / "index.npz") as z:
            for key in z.files:
                setattr(self, key, z[key])
        self.names = tuple(str(n) for n in self.names)
        self.count = min(limit, len(self.id)) if limit else len(self.id)
        self.path, self._file = folder / "photos.bin", None

    def __len__(self) -> int:
        return self.count

    def __getstate__(self) -> dict:                         # every worker process opens the file itself
        return {**self.__dict__, "_file": None}

    def image(self, i: int, scale: float = 1.0) -> np.ndarray:
        """Photo i, uint8 BGR, from the smallest copy that still has the detail for being shown at `scale`."""
        if self._file is None:
            self._file = np.memmap(self.path, np.uint8, "r")
        at = 2 * i + (scale <= .5)
        flag = cv2.IMREAD_REDUCED_COLOR_2 if scale <= .25 else cv2.IMREAD_COLOR
        return cv2.imdecode(self._file[self.offset[at]:self.offset[at + 1]], flag)

    def object_classes(self, i: int) -> np.ndarray:
        return self.cls[self.objects[i]:self.objects[i + 1]]

    def outlines(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Corners (P, 2) in 0-1 of all rings of photo i back to back; where each ring starts, plus the end; which
        ring each object starts with, plus the end."""
        rings = self.rings[self.objects[i]:self.objects[i + 1] + 1]
        corners = self.corners[rings[0]:rings[-1] + 1]
        return self.points[corners[0]:corners[-1]], corners - corners[0], rings - rings[0]

    def draw_weights(self, floor: float) -> np.ndarray:
        """Chance of drawing each photo. A class present in a share f < `floor` of the photos raises the photos
        that show it by sqrt(floor / f) (repeat-factor sampling, Gupta et al. 2019), so rare things are seen."""
        classes = self.checked.shape[1]
        shows = np.zeros((self.count, classes), bool)
        end = self.objects[self.count]
        shows[np.repeat(np.arange(self.count), np.diff(self.objects[:self.count + 1])), self.cls[:end]] = True
        share = shows.mean(0)
        repeat = np.sqrt(np.maximum(1, floor / np.maximum(share, 1e-9)))
        w = np.where(shows, repeat, 1.0).max(1)
        return w / w.sum()


# --------------------------------------------------------------------------- one training canvas


@dataclass
class Batch:
    """What the network and the losses need. N objects and K ignored regions over the B photos.

    A mosaic joins photos that were searched for different classes, so `checked` holds one row per
    quadrant; `split` is the point where the four quadrants meet (pixels).
    """

    images: torch.Tensor        # (B, 3, H, W) uint8 RGB, channels-last
    maps: torch.Tensor          # (B, H / 4, W / 4) uint8: 0 = background, s = the object with slot s
    boxes: torch.Tensor         # (N, 4) float32 x0, y0, x1, y1 in pixels
    labels: torch.Tensor        # (N,) int64
    photo: torch.Tensor         # (N,) int64, which photo of the batch
    slot: torch.Tensor          # (N,) int64, 1..255, its value in `maps`
    checked: torch.Tensor       # (B, 4, C) bool; quadrants: top left, top right, bottom left, bottom right
    split: torch.Tensor         # (B, 2) float32 x, y
    ignore: torch.Tensor        # (K, 6) float32 photo, class, x0, y0, x1, y1

    def to(self, device: torch.device) -> "Batch":
        return Batch(*(getattr(self, f).to(device, non_blocking=True) for f in self.__dataclass_fields__))

    def pin_memory(self) -> "Batch":
        return Batch(*(getattr(self, f).pin_memory() for f in self.__dataclass_fields__))


@dataclass
class Augment:
    """zoom: size of a photo relative to the canvas, drawn log-uniformly. hue, saturation, value: jitter."""

    mosaic: float = 1.0                         # chance of joining four photos instead of showing one
    zoom: list[float] = field(default_factory=lambda: [0.5, 1.5])
    flip: float = 0.5
    hue: float = 0.015
    saturation: float = 0.7
    value: float = 0.4


class _Canvas:
    """Photos and objects placed so far on one training image."""

    def __init__(self, image: np.ndarray, classes: int):
        self.image = image
        self.objects: list[tuple[int, np.ndarray, list[np.ndarray]]] = []       # class, box, rings
        self.ignore: list[tuple[int, np.ndarray]] = []
        self.checked = np.ones((4, classes), bool)
        self.split = np.array(image.shape[1::-1], np.float32)

    def place(self, pack: Pack, i: int, scale: float, flip: bool, region: tuple[int, int, int, int], at: tuple[float, float]) -> None:
        """Show photo i, `scale` canvas pixels per photo pixel, with its corner at `at`, only inside `region`."""
        x0, y0, x1, y1 = region
        h, w = pack.size[i]
        photo = pack.image(i, scale)
        a, b = max(x0, int(np.ceil(at[0]))), max(y0, int(np.ceil(at[1])))
        c, d = min(x1, int(at[0] + w * scale)), min(y1, int(at[1] + h * scale))
        if a >= c or b >= d:
            return
        sx, sy = w * scale / photo.shape[1], h * scale / photo.shape[0]
        m = np.array([[1 / sx, 0, (a + .5 - at[0]) / sx - .5], [0, 1 / sy, (b + .5 - at[1]) / sy - .5]], np.float32)
        if flip:
            m[0] = [-m[0, 0], 0, photo.shape[1] - 1 - m[0, 2]]
        cv2.warpAffine(photo, m, (c - a, d - b), dst=self.image[b:d, a:c], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_REPLICATE)

        shift, size = np.array(at, np.float32), np.array([w * scale, h * scale], np.float32)
        lo, hi = np.array([a, b], np.float32), np.array([c, d], np.float32)

        def move(points: np.ndarray) -> np.ndarray:
            p = points * size
            if flip:
                p[:, 0] = size[0] - p[:, 0]
            return p + shift

        points, corners, rings = pack.outlines(i)
        if len(points):
            whole, starts = move(points), corners[rings[:-1]]
            seen = np.clip(whole, lo, hi)
            boxes = np.hstack([np.minimum.reduceat(seen, starts), np.maximum.reduceat(seen, starts)])
            full = np.maximum.reduceat(whole, starts) - np.minimum.reduceat(whole, starts)
            side = boxes[:, 2:] - boxes[:, :2]
            # what is left of an object at the edge of its photo may be a sliver: neither a target nor background
            target = (side.min(1) >= 2) & (side.prod(1) >= .1 * full.prod(1))
            for k, cls in enumerate(pack.object_classes(i).tolist()):
                if target[k]:
                    outline = [seen[corners[r]:corners[r + 1]] for r in range(rings[k], rings[k + 1])]
                    self.objects.append((cls, boxes[k], outline))
                elif side[k].min() > 0:
                    self.ignore.append((cls, boxes[k]))
        for k in range(pack.ignores[i], pack.ignores[i + 1]):
            q = np.clip(move(pack.ignore_box[k].reshape(2, 2)), lo, hi)
            self.ignore.append((int(pack.ignore_cls[k]), np.concatenate([q.min(0), q.max(0)])))

    def instance_map(self) -> tuple[np.ndarray, list[int]]:
        """Paint the objects large to small, so a small one in front stays whole. Returns the map at the
        prototypes' stride and the objects in the order of their slots (1, 2, ...)."""
        order = sorted(range(len(self.objects)), key=lambda k: -float(np.prod(self.objects[k][1][2:] - self.objects[k][1][:2])))
        for k in order[MAX_OBJECTS:]:
            self.ignore.append(self.objects[k][:2])
        order = order[:MAX_OBJECTS]
        full = np.zeros(self.image.shape[:2], np.uint8)
        for slot, k in enumerate(order, 1):
            rings = [np.round((r - .5) * 16).astype(np.int32) for r in self.objects[k][2]]
            cv2.fillPoly(full, rings, slot, shift=4)
        return full[PROTO_STRIDE // 2::PROTO_STRIDE, PROTO_STRIDE // 2::PROTO_STRIDE], order


def _jitter(image: np.ndarray, aug: Augment, rng: np.random.Generator) -> None:
    """Random hue, saturation and brightness, in place, by table lookup."""
    gain = 1 + rng.uniform(-1, 1, 3) * (aug.hue, aug.saturation, aug.value)
    ramp = np.arange(256, dtype=np.float32)
    lut = np.stack([ramp * gain[0] % 180, np.clip(ramp * gain[1], 0, 255), np.clip(ramp * gain[2], 0, 255)], 1)
    hsv = cv2.LUT(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), lut.astype(np.uint8).reshape(256, 1, 3))
    cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR, dst=image)


def compose(pack: Pack, photos: np.ndarray, image: np.ndarray, aug: Augment, rng: np.random.Generator) -> _Canvas:
    """Fill `image` (S, S, 3) with one photo or, given four, with a mosaic around a random point."""
    side = image.shape[0]
    canvas = _Canvas(image, pack.checked.shape[1])
    image[:] = PAD
    zoom = np.exp(rng.uniform(*np.log(aug.zoom), len(photos)))
    flips = rng.random(len(photos)) < aug.flip
    if len(photos) == 1:
        i = int(photos[0])
        h, w = pack.size[i]
        scale = zoom[0] * side / max(h, w)
        at = tuple(rng.uniform(min(0, side - d * scale), max(0, side - d * scale)) for d in (w, h))
        canvas.place(pack, i, scale, bool(flips[0]), (0, 0, side, side), at)
        canvas.checked[:] = pack.checked[i]
        return canvas
    cx, cy = (int(v) for v in rng.uniform(.25, .75, 2) * side)
    canvas.split[:] = cx, cy
    for q, i in enumerate(int(p) for p in photos):
        right, low = q % 2, q // 2
        region = (cx if right else 0, cy if low else 0, side if right else cx, side if low else cy)
        h, w = pack.size[i]
        scale = zoom[q] * side / max(h, w)
        at = []
        for lo, hi, d, far in ((region[0], region[2], w * scale, right), (region[1], region[3], h * scale, low)):
            # a photo larger than its quadrant shows a random part; a smaller one leans on the centre of the canvas
            slack = (hi - lo) - d
            at.append(lo + rng.uniform(slack, 0) if slack < 0 else (lo if far else hi - d))
        canvas.place(pack, i, scale, bool(flips[q]), region, tuple(at))
        canvas.checked[q] = pack.checked[i]
    return canvas


def to_batch(images: np.ndarray, canvases: list[_Canvas]) -> Batch:
    """images: (B, H, W, 3) uint8 BGR, the arrays the canvases drew on; turned to RGB in place."""
    b, h, w = images.shape[:3]
    maps = np.empty((b, h // PROTO_STRIDE, w // PROTO_STRIDE), np.uint8)
    boxes, labels, photo, slot, ignore = [], [], [], [], []
    for n, c in enumerate(canvases):
        cv2.cvtColor(images[n], cv2.COLOR_BGR2RGB, dst=images[n])
        maps[n], order = c.instance_map()
        for s, k in enumerate(order, 1):
            labels.append(c.objects[k][0]), boxes.append(c.objects[k][1]), photo.append(n), slot.append(s)
        ignore += [(n, cls, *box) for cls, box in c.ignore]
    ints = lambda v: torch.tensor(v, dtype=torch.int64)
    return Batch(torch.from_numpy(images).permute(0, 3, 1, 2), torch.from_numpy(maps),
                 torch.from_numpy(np.array(boxes, np.float32).reshape(-1, 4)), ints(labels), ints(photo), ints(slot),
                 torch.from_numpy(np.stack([c.checked for c in canvases])), torch.from_numpy(np.stack([c.split for c in canvases])),
                 torch.from_numpy(np.array(ignore, np.float32).reshape(-1, 6)))


class TrainBatches(torch.utils.data.Dataset):
    """Item s = the batch of training step s."""

    def __init__(self, pack: Pack, batch: int, sizes: "SizeSchedule", aug: Augment, seed: int, rare: float, plain_from: int,
                 threads: int = 1):
        """rare: see `Pack.draw_weights`. plain_from: from this step on, single photos instead of mosaics, so
        that training ends on pictures that look like those the network will meet. threads: how many share the
        images of a batch (OpenCV works outside Python's global lock); the result does not depend on it."""
        self.threads = threads
        self.pack, self.batch, self.sizes, self.aug, self.seed, self.plain_from = pack, batch, sizes, aug, seed, plain_from
        self.cumulative = np.cumsum(pack.draw_weights(rare))

    def __len__(self) -> int:
        return self.sizes.steps

    def __getitem__(self, step: int) -> Batch:
        side = self.sizes(step)
        images = np.empty((self.batch, side, side, 3), np.uint8)

        def draw(n: int) -> _Canvas:
            rng = np.random.default_rng((self.seed, step, n))
            tiles = 4 if step < self.plain_from and rng.random() < self.aug.mosaic else 1
            photos = np.minimum(np.searchsorted(self.cumulative, rng.random(tiles)), len(self.pack) - 1)
            canvas = compose(self.pack, photos, images[n], self.aug, rng)
            _jitter(images[n], self.aug, rng)
            return canvas

        if self.threads > 1:
            with ThreadPoolExecutor(self.threads) as pool:
                return to_batch(images, list(pool.map(draw, range(self.batch))))
        return to_batch(images, [draw(n) for n in range(self.batch)])


@dataclass
class SizeSchedule:
    """Which image size a step uses: `sizes[k]` for the share `shares[k]` of the steps, small to large.

    The cost of a step follows the pixels, and the first part of training learns coarse things that small
    images show as well (progressive resizing, Howard 2018; Tan & Le 2021).
    """

    sizes: list[int]
    shares: list[float]
    steps: int

    def __post_init__(self):
        if len(self.sizes) != len(self.shares) or any(s % STRIDES[-1] for s in self.sizes):
            raise ValueError(f"train.sizes {self.sizes} need one share each ({self.shares}) and must be multiples of {STRIDES[-1]}")
        self.ends = np.round(np.cumsum(self.shares) / np.sum(self.shares) * self.steps).astype(int)

    def __call__(self, step: int) -> int:
        return self.sizes[int(np.searchsorted(self.ends[:-1], step, side="right"))]


def train_loader(data: TrainBatches, start: int, workers: int, pin: bool) -> Iterator[Batch]:
    """Batches of the steps start, start + 1, ...

    workers > 0 processes prepare them ahead, which suits a GPU. With 0 they are prepared between two steps, by
    `data.threads` threads. That is the better choice when the step runs on the CPU too: a step is split evenly
    over the cores and waits for its slowest part, so a worker that borrows one core slows all of them.
    """
    if workers == 0:
        return (data[s] for s in range(start, len(data)))
    return iter(torch.utils.data.DataLoader(
        data, batch_size=None, sampler=range(start, len(data)), num_workers=workers, pin_memory=pin,
        worker_init_fn=_worker_init, prefetch_factor=2))


def _worker_init(_) -> None:
    cv2.setNumThreads(1)            # the cores belong to the training step
    torch.set_num_threads(1)


def eval_batches(pack: Pack, side: int, batch: int, photos: np.ndarray | None = None) -> Iterator[Batch]:
    """Every photo (or the given ones) once, whole, long side = `side`. Photos of similar shape share a batch,
    so little is padded."""
    photos = np.arange(len(pack)) if photos is None else photos
    order = photos[np.argsort(pack.size[photos, 0] / pack.size[photos, 1], kind="stable")]
    for start in range(0, len(order), batch):
        chosen = order[start:start + batch]
        scales = side / pack.size[chosen].max(1)
        h, w = (int(np.ceil(v / STRIDES[-1] - 1e-6)) * STRIDES[-1] for v in (pack.size[chosen] * scales[:, None]).max(0))
        images = np.full((len(chosen), h, w, 3), PAD, np.uint8)
        canvases = []
        for image, i, scale in zip(images, chosen, scales):
            canvas = _Canvas(image, pack.checked.shape[1])
            canvas.place(pack, int(i), float(scale), False, (0, 0, w, h), (0., 0.))
            canvas.checked[:] = pack.checked[i]
            canvases.append(canvas)
        yield to_batch(images, canvases)
