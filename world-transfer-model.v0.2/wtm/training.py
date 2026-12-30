"""Training by self-reconstruction, without pairs and without labels.

A training example is one entity of a real photo. Its two representations are taken apart, z^t from a cut-out that has
lost its light and has been turned, mirrored and damaged, z^i from the photo, and the network must put the entity back
as it was. It can't copy: what it is asked for, the light and the pose, is no longer in the cut-out.

The same batch is then shuffled, so that every entity takes the place of another one, as at inference. Nothing says how
that should look, but its light and its pose can be measured, and must be those of the place: the document's two losses.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from stwm_utils.tracking import Run
from stwm_utils.training import cosine_lr, keep_freed_memory
from torch import Tensor, nn

from .compose import Placement, cells, cut_windows, fill_holes, fit_frame, lay, turned, windows
from .config import Config, ModelCfg, TransferCfg
from .data import Photos, load_photos
from .entities import Entities
from .light import lit, log_gain, to_linear
from .losses import corners, light_gap, outline_gap, pieces, pixel_gap
from .nets import WorldTransfer, corrected
from .pose import ELONGATED, FACES, alignment, elongation, pose_error, pose_of
from .pretrained import STRIDE, Autoencoder, half_precision
from .purpose import Purpose
from .store import albedo

DESCRIPTION = ("**World Transfer Model v0.2**: rebuilds entities of real photos from two representations, colours and "
               "shape on one side, position, size, light and pose on the other. At inference the first comes from the "
               "entity of another world that has the same purpose.\n\n`val/colour` is the error of the rebuilt entities "
               "on photos it never trains on (mean absolute error of sRGB, 0-1), `val/light` and `val/pose` how far an "
               "entity put in another one's place is from the light and the pose of that place. Lower is better for all "
               "of them.")


VAL_BATCHES = 8
FINE = 4                                # samples of a mask along the side of a latent cell, in training


class Networks(nn.Module):
    """Everything a checkpoint holds: the WTM, trained, and what was solved for in closed form."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.align = cfg.align
        self.wtm = WorldTransfer(cfg.width, cfg.blocks)
        self.purpose = Purpose(cfg.purpose, cfg.scene_weight, cfg.height_weight)


@dataclass
class Scenes:
    """The scene of each of B entities: what a rebuilt entity is compared with."""
    latent: Tensor                      # (B, 16, g, g)
    labels: Tensor                      # (B, H, W) uint8: which entity each pixel shows; objects have the lowest numbers
    objects: Tensor                     # (B,) how many objects there are

    def to(self, device: torch.device) -> "Scenes":
        return Scenes(self.latent.to(device), self.labels.to(device), self.objects.to(device))


@dataclass
class Task:
    """Entities to draw in windows of one size, h = w cells, with all that the frozen networks have to say about them.

    Nothing in it depends on a trained weight, so a task can be kept and used again."""
    code: Tensor                        # (B, 16, h, w) z^t of the reference, laid in its place
    mask: Tensor                        # (B, 1, FINE·h, FINE·w) its mask there
    q: Tensor                           # (B, 2, h, w) where each cell lies on it, -1 to 1 from edge to edge
    pose: Tensor                        # (B, 3) of the reference
    size: Tensor                        # (B, 2) width and height of its canvas, shares of the scene
    light: Tensor                       # (B, 5) z^i: light and ...
    wanted: Tensor                      # (B, 3) ... pose of the place
    region: Tensor                      # (B,) bool
    # for an entity that is back in its own place: the scene's latent (B, 16, h, w), and where the photo shows the entity
    # and other objects, (B, 2, FINE·h, FINE·w)
    truth: tuple[Tensor, Tensor] | None = None
    # for one in another one's place: (B, 3, h, w) its own colours in the light of the place, linear RGB
    glow: Tensor | None = None

    def packed(self) -> "Task":
        """The same with its larger parts in half precision."""
        return replace(self, code=self.code.half(), mask=self.mask.half(),
                       truth=self.truth and tuple(x.half() for x in self.truth),
                       glow=None if self.glow is None else self.glow.half())

    @property
    def alpha(self) -> Tensor:
        """(B, 1, h, w): how much of each cell the reference covers."""
        return F.avg_pool2d(self.mask.float(), FINE)


def prepare(autoencoder: Autoencoder, value: Tensor, pose: Tensor, placement: Placement, light: Tensor, wanted: Tensor,
            region: Tensor, size: int, origin: Tensor, grid: int) -> tuple[Task, Tensor]:
    """The TransformEncoder on (B, 4, K, K) references, 0-1, each at the size and in the place where it is needed.

    Returns the task and the (B, 4, 8h, 8w) pixels it was made from."""
    laid, _ = lay(value, placement, origin * STRIDE, size * STRIDE, grid * STRIDE)
    q = (cells(origin, size, grid) - placement.frame[:, :2, None, None]) / placement.frame[:, 2:, None, None]
    mask = F.avg_pool2d(laid[:, 3:], STRIDE // FINE)
    return Task(autoencoder.encode(laid[:, :3]), mask, q, pose, 2 * placement.frame[:, 2:], light, wanted, region), laid


def draw(net: Networks, task: Task, half: bool) -> tuple[Tensor, Tensor]:
    """The WTM on a task: the latent (B, 16, h, w), and the change of the outline (B, 1, h, w)."""
    condition = torch.cat([task.light, task.wanted, task.pose, task.size.clamp_min(1e-3).log()], 1)
    light = log_gain(task.light, task.q.clamp(-1, 1))
    with torch.autocast(task.code.device.type, torch.bfloat16, enabled=half):
        latent, change = net.wtm(task.code.float(), task.alpha, light, task.q, condition)
    return latent, torch.where(task.q.abs().amax(1, keepdim=True) < 1.15, change, 0.0)


def perturb(rgba: Tensor, pose: Tensor, region: Tensor, cfg: TransferCfg, g: torch.Generator) -> tuple[Tensor, Tensor]:
    """Another view of (B, 4, K, K) cut-outs: objects are turned, mirrored and damaged. Returns it with its pose, (B, 3).

    An object is only turned if it has an axis and only mirrored if it has a heavier side. Otherwise its outline would
    not tell that something was done to it, and the network would be asked to guess."""
    n, device, k = len(rgba), rgba.device, rgba.shape[-1]
    draw_ = lambda *shape: torch.rand(*shape, generator=g).to(device)       # noqa: E731
    mirror = (draw_(n) < 0.5) & (pose[:, 2].abs() > FACES) & ~region
    turn = (draw_(n) * 2 - 1) * math.radians(cfg.turn) * ((elongation(pose) > ELONGATED) & ~region)
    seen = turned(rgba, mirror, turn)
    now = pose_of(seen[:, 3:]) * ~region[:, None]
    at = (torch.arange(k, device=device) + 0.5) / k
    # a straight cut that takes up to 40% of the canvas from one side, or a hole
    along = torch.where((draw_(n) < 0.5)[:, None], at, at.flip(0))
    cut = along[:, None, :].expand(n, k, k) < 0.4 * draw_(n)[:, None, None]
    cut = torch.where((draw_(n) < 0.5)[:, None, None], cut, cut.mT)
    centre, half = draw_(n, 2), 0.1 + 0.15 * draw_(n, 2)
    hole = (((at[None] - centre[:, :1]).abs() < half[:, :1])[:, None, :]
            & ((at[None] - centre[:, 1:]).abs() < half[:, 1:])[:, :, None])
    lost = torch.where((draw_(n) < 0.5)[:, None, None], cut, hole) & ((draw_(n) < cfg.damage) & ~region)[:, None, None]
    kept = seen[:, 3:] * ~lost[:, None]
    kept = torch.where(kept.mean((1, 2, 3), keepdim=True) > 0.05, kept, seen[:, 3:])       # never lose everything
    return torch.cat([fill_holes(torch.cat([seen[:, :3], kept], 1)), kept], 1), now


def shuffled(region: Tensor, g: torch.Generator) -> Tensor:
    """A permutation that gives every object another object, and every region another region."""
    out = torch.arange(len(region))
    for kind in (region.cpu(), ~region.cpu()):
        i = kind.nonzero()[:, 0]
        i = i[torch.randperm(len(i), generator=g)]
        out[i] = i.roll(1)
    return out.to(region.device)


def make_batch(autoencoder: Autoencoder, e: Entities, scenes: Scenes, cfg: TransferCfg, align: bool,
               g: torch.Generator) -> list[Task]:
    """Every entity of a batch twice: damaged and to be put back, and in the place of another one.

    Makes no use of the network that is trained."""
    grid, everyone = scenes.latent.shape[-1], torch.arange(len(e), device=scenes.latent.device)
    value, pose = perturb(albedo(e.crop, e.light, e.region).float() / 255, e.pose, e.region, cfg, g)
    tasks = []

    def steer(poses: Tensor) -> tuple[Tensor, Tensor]:
        if align:
            return alignment(poses, e.pose)
        return torch.zeros_like(e.region), torch.zeros(len(e), device=value.device)

    mirror, turn = steer(pose)
    home = Placement(e.frame, mirror & ~e.region, torch.where(e.region, 0.0, turn))
    size, origin = windows(home, grid)
    own = scenes.labels == e.label[:, None, None]
    other = (scenes.labels > 0) & (scenes.labels <= scenes.objects[:, None, None]) & ~own
    seen = F.avg_pool2d(torch.stack([own, other], 1).float(), STRIDE // FINE)
    for s in size.unique().tolist():
        i = (size == s).nonzero()[:, 0]
        task, _ = prepare(autoencoder, value[i], pose[i], home[i], e.light[i], e.pose[i], e.region[i], s, origin[i], grid)
        task.truth = (cut_windows(scenes.latent, everyone[i], origin[i], s),
                      cut_windows(seen, everyone[i], origin[i] * FINE, s * FINE))
        tasks.append(task)

    j = shuffled(e.region, g)
    mirror, turn = steer(pose[j])
    away = fit_frame(value[j, 3:], mirror, turn, e.box, e.frame, e.region)
    size, origin = windows(away, grid)
    for s in size.unique().tolist():
        i = (size == s).nonzero()[:, 0]
        task, laid = prepare(autoencoder, value[j[i]], pose[j[i]], away[i], e.light[i], e.pose[i], e.region[i], s,
                             origin[i], grid)
        # what the light loss compares with: its own colours in the light of the place, in closed form
        fine = F.interpolate(task.q, scale_factor=STRIDE, mode="bilinear", align_corners=False)
        task.glow = F.avg_pool2d(to_linear(lit(laid[:, :3], task.light, fine.clamp(-1, 1))), STRIDE)
        tasks.append(task)
    return tasks


def stands(shape: Tensor, q: Tensor) -> Tensor:
    """The pose (B, 3) of corrected masks (B, 1, FINE·h, FINE·w).

    `corrected` leaves empty places a little below 0. A pose divides by the area of a mask: with negative parts that comes
    near 0, the pose explodes, and the network finds poses that no outline has."""
    return pose_of(F.avg_pool2d(shape.clamp(0, 1), FINE), q)


def batch_losses(net: Networks, autoencoder: Autoencoder, tasks: list[Task], cfg: TransferCfg,
                 g: torch.Generator) -> dict[str, Tensor]:
    """The unweighted terms of the loss."""
    cut, outlines, glows, poses, kept = [], [], [], [], []
    for task in tasks:
        latent, change = draw(net, task, autoencoder.half)
        shape, objects = corrected(task.mask.float(), change), ~task.region
        if task.truth:
            target, (own, other) = task.truth[0].float(), task.truth[1].float().split(1, 1)
            corner = corners(F.avg_pool2d(own, FINE), cfg.patch, g)
            cut.append([pieces(latent, corner, cfg.patch), pieces(target, corner, cfg.patch),
                        pieces(own, corner * FINE, cfg.patch * FINE)])
            outlines.append(outline_gap(shape, own, other)[objects])
        else:
            corner = corners(task.alpha, cfg.patch, g)
            glows.append([pieces(x, corner, cfg.patch) for x in (latent, task.glow.float(), task.alpha, task.q)])
            kept.append(outline_gap(shape, task.mask.float(), torch.zeros_like(shape))[objects])
            poses.append(pose_error(stands(shape, task.q), task.wanted)[objects])
    return {"colour": pixel_gap(*(torch.cat(x) for x in zip(*cut)), autoencoder).mean(),
            "shape": torch.cat(outlines).mean(), "keep": torch.cat(kept).mean(),
            "light": light_gap(*(torch.cat(x) for x in zip(*glows)), autoencoder).mean(), "pose": torch.cat(poses).mean()}


def weigh(terms: dict[str, Tensor], cfg: TransferCfg) -> Tensor:
    """L = L_rec + lambda_l · L_lighting + lambda_p · L_pose, where L_rec has a part for each half of z^t.

    The shape is held in the entity's own place and in the other one. Without the second, `keep`, the network satisfies
    L_pose with paint beside the object (README, "What went wrong first")."""
    return (terms["colour"] + cfg.w_shape * terms["shape"] + cfg.w_keep * terms["keep"]
            + cfg.w_light * terms["light"] + cfg.w_pose * terms["pose"])


def sample(photos: Photos, n: int, region_share: float, g: torch.Generator) -> tuple[Entities, Scenes]:
    """n random entities, a fixed share of them regions, and the scene of each."""
    region = photos.entities.region
    wanted = round(n * region_share)
    rows = []
    for pool, count in ((region.nonzero()[:, 0], wanted), ((~region).nonzero()[:, 0], n - wanted)):
        rows.append(pool[torch.randint(len(pool), (count,), generator=g)])
    e = photos.entities[torch.cat(rows)]
    objects = torch.bincount(photos.entities.scene[~region], minlength=len(photos.world))
    return e, Scenes(photos.latent[e.scene].float(), photos.labels[e.scene], objects[e.scene])


def pick_device(name: str) -> torch.device:
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def train(cfg: Config, train_photos: Photos | None = None, val_photos: Photos | None = None,
          autoencoder: Autoencoder | None = None) -> Path:
    """Fit the closed-form parts, train the WTM, record it in MLflow. Returns the checkpoint's path."""
    torch.set_num_threads(cfg.run.threads or os.cpu_count())
    keep_freed_memory()
    torch.manual_seed(cfg.run.seed)
    device, t = pick_device(cfg.run.device), cfg.transfer
    pictures = train_photos or load_photos(cfg.data, "train", cfg.data.train_scenes, str(device), cfg.run.precision)
    held_out = val_photos or load_photos(cfg.data, "val", cfg.data.val_scenes, str(device), cfg.run.precision)
    autoencoder = autoencoder or Autoencoder().to(device)
    autoencoder.half = half_precision(cfg.run.precision, device)
    net = Networks(cfg.model)
    agreement = net.purpose.fit(pictures.entities)
    net.to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.wtm.parameters(), t.lr, weight_decay=t.weight_decay, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: cosine_lr(step, t.warmup, t.steps))
    g = torch.Generator().manual_seed(100 + cfg.run.seed)

    @torch.no_grad()
    def new_batch(photos: Photos, generator: torch.Generator) -> list[Task]:
        e, scenes = sample(photos, t.batch, t.region_share, generator)
        return make_batch(autoencoder, e.to(device), scenes.to(device), t, net.align, generator)

    same = torch.Generator().manual_seed(0)
    checks = [new_batch(held_out, same) for _ in range(VAL_BATCHES)]
    pool: list[list[Task]] = []
    path = Path(cfg.run.ckpt_dir) / f"{cfg.run_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with Run(cfg.run.tracking_uri, cfg.run_name, cfg.run.experiment, asdict(cfg), DESCRIPTION, tags=["wtm"]) as run:
        run.add_model("wtm", net.wtm, role="World Transfer Model")
        run.log({"data/train_entities": len(pictures.entities), "data/val_entities": len(held_out.entities),
                 "closed_form/purpose_agreement": agreement[0].item()}, 0)
        run.log({f"val/{k}": v for k, v in validate(net, autoencoder, checks, t).items()}, 0)
        since = time.perf_counter()
        for step in range(t.steps):
            if t.pool and step >= t.pool:
                tasks = pool[int(torch.randint(len(pool), (), generator=g))]
            else:
                tasks = new_batch(pictures, g)
                if t.pool:
                    pool.append([task.packed() for task in tasks])
            terms = batch_losses(net, autoencoder, tasks, t, g)
            loss = weigh(terms, t)
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(net.wtm.parameters(), t.grad_clip)
            opt.step()
            schedule.step()
            last = step == t.steps - 1
            if step % t.log_every == 0 or last:
                run.log({"train/loss": loss.item(), "train/grad_norm": norm.item(),
                         "train/lr": schedule.get_last_lr()[0]}
                        | {f"train/{k}": v.item() for k, v in terms.items()}, step, t.steps)
            if (step and step % t.eval_every == 0) or last:
                scores = validate(net, autoencoder, checks, t)
                run.log({f"val/{k}": v for k, v in scores.items()}, step)
                print(f"{cfg.run_name} step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in scores.items())
                      + f" ({(time.perf_counter() - since) / (step + 1):.3f} s per step)", flush=True)
        torch.save({"config": asdict(cfg), "state": net.state_dict()}, path)
    return path


@torch.no_grad()
def validate(net: Networks, autoencoder: Autoencoder, batches: list[list[Task]], cfg: TransferCfg) -> dict[str, float]:
    """The mean of every term over the same few batches of photos that are never trained on."""
    g = torch.Generator().manual_seed(0)
    rows = [{k: v.item() for k, v in batch_losses(net, autoencoder, tasks, cfg, g).items()} for tasks in batches]
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[Networks, Config]:
    """The networks of a checkpoint written by `train`, in eval mode, and the config they were trained with."""
    from stwm_utils.config import _merge

    saved = torch.load(path, weights_only=True)
    cfg = Config()
    _merge(cfg, saved["config"])
    net = Networks(cfg.model)
    net.load_state_dict(saved["state"])
    return net.to(device).eval().requires_grad_(False), cfg
