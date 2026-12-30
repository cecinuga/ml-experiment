"""The training data: photos cut into entities, and what the frozen networks say about them.

The frozen networks give the same answer every time, so they are asked once and the answers are kept on disk
(`data.cache_dir`). A training step then runs none of them, which is most of what makes the training fast on a CPU.
The arrays are read through memory maps: a big dataset costs disk, not memory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .config import DataCfg
from .entities import Cut, Entities, read_lines, read_scene
from .light import scene_light, shading
from .pose import pose_of
from .pretrained import Appearance, Autoencoder, half_precision

CHUNK = 16                              # scenes the frozen networks see at once
VERSION = 1                             # of what the cache holds: raise it when an entity is described differently


@dataclass
class Photos:
    """Scenes with their entities. `latent` and `look` are of whole scenes."""
    entities: Entities
    latent: Tensor                      # (S, 16, g, g) float16: the scene in the autoencoder's space, the target
    look: Tensor                        # (S, 1280) what the whole picture looks like to MobileNetV2
    labels: Tensor                      # (S, H, W) uint8: which entity each pixel shows, as in Cut
    world: Tensor                       # (S,) index into `worlds`
    worlds: list[str]
    lines: list[dict]                   # captions, licence and source of every photo
    folder: Path                        # of the split they come from
    cfg: DataCfg

    def scene(self, number: int) -> tuple[Entities, Cut]:
        """The entities of one scene, and its picture and map, read again from the dataset."""
        return (self.entities[self.entities.scene == number],
                read_scene(self.folder, self.lines[number], self.cfg))


def to_float(images_u8: np.ndarray | Tensor) -> Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) in 0-1."""
    return torch.as_tensor(images_u8).permute(0, 3, 1, 2).float() / 255


def describe(cuts: list[Cut], look: Appearance, first_scene: int = 0) -> tuple[Entities, Tensor]:
    """The entities of a few scenes with everything that needs no training, and the (S, 1280) looks of the scenes."""
    device = look.mean.device
    counts = torch.tensor([len(c.names) for c in cuts])
    images = to_float(np.stack([c.image for c in cuts])).to(device)
    crops = torch.from_numpy(np.concatenate([c.crops for c in cuts])).permute(0, 3, 1, 2)
    region = torch.from_numpy(np.concatenate([c.region for c in cuts]))
    boxes = torch.from_numpy(np.concatenate([c.boxes for c in cuts]))
    rgba = crops.to(device).float() / 255
    scene = torch.arange(len(cuts)).repeat_interleave(counts)
    light = torch.cat([scene_light(images)[scene.to(device)], shading(rgba[:, :3], rgba[:, 3:])], 1)
    pose = pose_of(rgba[:, 3:]) * ~region.to(device)[:, None]
    looks = torch.cat([look(x).float() for x in rgba[:, :3].split(64)]) if len(rgba) else rgba.new_zeros(0, 1280)
    edge = 1.5 / images.shape[-1]
    return Entities(crops, torch.from_numpy(np.concatenate([c.frames for c in cuts])), boxes, region,
                    (boxes[:, :2] > edge).all(1) & (boxes[:, 2:] < 1 - edge).all(1),
                    torch.cat([torch.arange(1, n + 1, dtype=torch.uint8) for n in counts.tolist()]), light.cpu(),
                    pose.cpu(), looks.cpu(), scene + first_scene, [n for c in cuts for n in c.names]), look(images).cpu()


def pick_lines(lines: list[dict], per_world: int) -> list[dict]:
    """The first `per_world` photos of each world; get_dataset.py wrote them in a random order."""
    seen: dict[str, int] = {}
    out = []
    for line in lines:
        seen[line["world"]] = seen.get(line["world"], 0) + 1
        if per_world < 0 or seen[line["world"]] <= per_world:
            out.append(line)
    return out


def load_photos(cfg: DataCfg, split: str, per_world: int = -1, device: str = "cpu", precision: str = "auto",
                pretrained: bool = True) -> Photos:
    """`split` ("train", "val" or "test") of the dataset, at most `per_world` photos of each world (-1: all).

    The first call writes the cache, later ones only map it."""
    lines = pick_lines(read_lines(Path(cfg.dir) / split), per_world)
    key = json.dumps([VERSION, asdict(cfg) | {"cache_dir": "", "train_scenes": 0, "val_scenes": 0, "dir": ""}, pretrained,
                      [line["image"] for line in lines]])
    folder = Path(cfg.cache_dir) / f"{split}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
    if not (folder / "index.json").exists():
        if not lines:
            raise SystemExit(f"{Path(cfg.dir) / split} has no photos. Run scripts/get_dataset.py first.")
        _write(folder, Path(cfg.dir) / split, lines, cfg, torch.device(device), precision, pretrained)
    index = json.loads((folder / "index.json").read_text("utf-8"))
    a = {k: torch.from_numpy(np.memmap(folder / k, dtype, "c", shape=tuple(shape)))
         for k, (dtype, shape) in index["arrays"].items()}
    part = {k.removeprefix("entity_"): v for k, v in a.items() if k.startswith("entity_")}
    return Photos(Entities(**part, names=index["names"]), a["latent"], a["look"], a["labels"], a["world"],
                  index["worlds"], lines, Path(cfg.dir) / split, cfg)


@torch.inference_mode()
def _write(folder: Path, source: Path, lines: list[dict], cfg: DataCfg, device: torch.device, precision: str,
           pretrained: bool) -> None:
    look, autoencoder = Appearance(pretrained).to(device), Autoencoder(pretrained).to(device)
    autoencoder.half = half = half_precision(precision, device)
    worlds = sorted({line["world"] for line in lines})
    part = folder.with_suffix(".part")                          # renamed when it is whole, so a stopped run leaves none
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    arrays: dict[str, tuple[str, list[int]]] = {}
    names: list[str] = []
    with ThreadPoolExecutor() as pool, torch.autocast(device.type, torch.bfloat16, enabled=half):
        for start in range(0, len(lines), CHUNK):
            some = lines[start:start + CHUNK]
            cuts = list(pool.map(lambda line: read_scene(source, line, cfg), some))
            images = to_float(np.stack([c.image for c in cuts]))
            entities, looks = describe(cuts, look, start)
            row = {f"entity_{k}": v for k, v in vars(entities).items() if k != "names"} | {
                "latent": autoencoder.encode(images).cpu().half(),
                "look": looks.float(),
                "labels": torch.from_numpy(np.stack([c.labels for c in cuts])),
                "world": torch.tensor([worlds.index(line["world"]) for line in some])}
            for k, v in row.items():                            # written as it comes: memory does not grow with the data
                array = v.contiguous().numpy()
                with (part / k).open("ab") as f:
                    array.tofile(f)
                dtype, shape = arrays.setdefault(k, (array.dtype.str, [0, *array.shape[1:]]))
                shape[0] += len(array)
            names += entities.names
            if (start // CHUNK) % 20 == 0 or start + CHUNK >= len(lines):
                print(f"cache of {source.name}: {min(start + CHUNK, len(lines))} of {len(lines)} photos", flush=True)
    (part / "index.json").write_text(json.dumps({"worlds": worlds, "names": names, "arrays": arrays}))
    part.replace(folder)
