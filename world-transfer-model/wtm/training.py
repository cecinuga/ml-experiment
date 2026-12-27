"""Training, without pairs and without labels of the target.

Both models learn from scenes of one world at a time: the target is always a real picture x of world b, and the only way
to a low loss is to read b's bank. Each object's best match is a damaged cut-out of the object itself, its other
matches are different entities of its kind: the network learns to draw the first one and to repair it with the rest.
(With other entities only, the target is a different individual than any the network sees, and the best answer to an
unpredictable target is the average of all of them: a blur. `data.follow = 0` does that, as an ablation.)

They differ in the input.

* Token WTM reads entities only. Its input is x's own layout, with the purposes as another world a would express them.
* Field WTM reads a picture. Its input is x sent to world a by `paste.py`: back-translation, the trick that trained
  machine translation without parallel text. The input is synthetic and flawed, the answer is real. The shadows of x are
  erased from it and rough ones are drawn under the pasted objects: otherwise the input would hold the answer's own
  shadows, and the network would never learn that shadows must change.

In both, the box and the light the network is told to produce are those of x: whatever tolerance is asked later, the
plan turns it into a box and a light, and obeying them is all the network has to learn.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from stwm_utils.tracking import Run
from stwm_utils.training import cosine_lr, keep_freed_memory

from .bank import Bank, Observation, Plan, build_bank, cut_out, make_plan, observe
from .config import Config, DataCfg, ModelCfg, TrainCfg
from .field_model import FieldWTM
from .judge import Judge
from .paste import paste, rough_shadows, shadow_zone
from .token_model import TokenWTM
from .tolerance import Tolerances
from .worlds import Scenes, Worlds, box_sides, draw_layouts, make_worlds, render

TRAIN_WORLDS, VAL_WORLDS, UNSEEN_WORLDS, JUDGE_WORLDS = 1000, 3000, 2000, 4000     # seeds of make_worlds
ANYWHERE = Tolerances(position=float("inf"), size=float("inf"), light=float("inf"))

# What MLflow shows as the description of a run, by model.kind
DESCRIPTIONS = {
    "token": "**Token WTM** (proposal A) redraws a scene with the entities of another world. It reads the scene as a list "
             "of objects, redraws each one from the target world's bank of entities, and stacks the drawings into a "
             "picture with their light and shadows.\n\n`val/picture` is its colour error on worlds it never trains on: "
             "lower is better.",
    "field": "**Field WTM** (proposal B) redraws a scene with the entities of another world. It reads the input picture and "
             "repaints all of it in one convolutional pass (a U-Net), guided by the entities of the target world's bank, "
             "placed where the new objects go.\n\n`val/picture` is its colour error on worlds it never trains on: lower "
             "is better.",
    "judge": "**Judge**, the ruler of the tolerance test and not a world-transfer model: a small network that marks the "
             "object pixels of a picture, so that position and size errors can be measured.\n\n`val/judge` is its error on "
             "worlds it never trains on: lower is better.",
}


@dataclass
class Batch:
    image: Tensor                           # what the model reads
    seen: Observation                       # ... and what is known about it
    plan: Plan
    bank: Bank
    target: Tensor                          # the real picture
    mask: Tensor                            # (B, 1, SIZE, SIZE) its objects


def build_model(cfg: ModelCfg) -> nn.Module:
    """The network a config describes, with random weights from torch's global generator."""
    if cfg.kind == "judge":
        return Judge()
    return TokenWTM(cfg.whole_world) if cfg.kind == "token" else FieldWTM(cfg.whole_world, cfg.keep_input)


def make_batch(worlds: Worlds, cfg: DataCfg, g: torch.Generator, needs_picture: bool) -> Batch:
    """Real scenes of a few worlds, each with its bank, and the input that the model must turn into them."""
    home = torch.randperm(len(worlds), generator=g)[:cfg.batch_worlds]
    row = torch.arange(len(home)).repeat_interleave(cfg.scenes_per_world)
    scenes = draw_layouts(worlds, home[row], g, cfg.variety)
    target, visible = render(scenes, worlds)
    truth = observe(scenes, worlds, visible, g)
    bank = build_bank(worlds, home, cfg.bank_per_purpose, g, cfg.variety)

    away = torch.randint(0, len(worlds), (len(home),), generator=g)
    foreign = observe(replace(scenes, world=away[row]), worlds, visible, g).meaning
    if needs_picture:
        away_bank = build_bank(worlds, away, cfg.bank_per_purpose, g, cfg.variety)
        out = make_plan(truth, away_bank, row, ANYWHERE, cfg.k)
        relit = torch.rand(len(row), 1, generator=g) < 0.5
        out = replace(out, light=torch.where(relit, out.light, truth.light))
        erase = shade = None
        if cfg.fake_shadows:
            erase = shadow_zone(truth, box_sides(scenes.log_size, scenes.log_aspect)[..., 0])
            shade = rough_shadows(truth, out, g)
        picture, pasted = paste(target, truth, out, away_bank, erase, shade)
        seen = replace(truth, meaning=foreign, bottom=out.bottom, log_size=out.log_size, light=out.light,
                       visible=pasted)
    else:
        picture, seen = target, replace(truth, meaning=foreign)
    plan = make_plan(seen, bank, row, Tolerances(), cfg.k)
    plan = replace(plan, bottom=truth.bottom, log_size=truth.log_size, light=truth.light)
    if cfg.follow:
        plan, bank = lead_with_target(plan, bank, scenes, worlds, home, cfg.follow, g)
    return Batch(picture, seen, plan, bank, target, visible.sum(1, keepdim=True).clamp(0, 1))


def lead_with_target(plan: Plan, bank: Bank, scenes: Scenes, worlds: Worlds, home: Tensor, share: float,
                     g: torch.Generator) -> tuple[Plan, Bank]:
    """Add a damaged cut-out of every target object to the bank, and make it the best match of a `share` of them."""
    w, m = bank.meaning.shape[:2]
    flat = scenes.purpose.view(w, -1)                                       # (W, scenes per world * OBJECTS)
    rows = home[:, None]
    extra = cut_out(worlds, rows, flat, scenes.jitter.reshape(w, flat.shape[1], *scenes.jitter.shape[2:]), g)
    bank = replace(bank, crop=torch.cat([bank.crop, extra], 1),
                   meaning=torch.cat([bank.meaning, worlds.meaning[rows, flat]], 1),
                   log_size=torch.cat([bank.log_size, scenes.log_size.view(w, -1)], 1),
                   log_aspect=torch.cat([bank.log_aspect, scenes.log_aspect.view(w, -1)], 1),
                   lift=torch.cat([bank.lift, worlds.lift[rows, flat]], 1))
    own = m + torch.arange(flat.shape[1]).view(1, -1).expand(w, -1).reshape(scenes.purpose.shape)
    lead = torch.rand(own.shape, generator=g) < share
    index = plan.index.clone()
    index[..., 0] = torch.where(lead, own, index[..., 0])
    aspect = torch.where(lead, scenes.log_aspect, plan.log_aspect)
    return replace(plan, index=index, log_aspect=aspect), bank


def training_loss(net: nn.Module, batch: Batch, cfg: TrainCfg) -> tuple[Tensor, dict[str, Tensor]]:
    """The loss and its unweighted terms."""
    picture, cover = net(batch.image, batch.seen, batch.plan, batch.bank)
    picture, cover = picture.float(), cover.float()
    old = batch.seen.visible.amax(1, keepdim=True)
    weight = 1 + cfg.object_weight * F.max_pool2d(torch.maximum(batch.mask, old), 3, 1, 1)
    terms = {"picture": ((picture - batch.target).abs() * weight).sum() / weight.sum() / 3,
             "cover": (cover - batch.mask).abs().mean()}
    loss = terms["picture"] + cfg.w_cover * terms["cover"]
    if isinstance(net, TokenWTM):
        crops = batch.bank.crop[:, ::3].flatten(0, 1)                       # a third is enough, and much faster
        back = net.rebuild(crops).float()
        terms["rebuild"] = ((back[:, :3] - crops[:, :3]).abs() * crops[:, 3:]).mean() + (
            back[:, 3:] - crops[:, 3:]).abs().mean()
        loss = loss + cfg.w_rebuild * terms["rebuild"]
    return loss, terms


def judge_loss(net: Judge, worlds: Worlds, cfg: DataCfg, g: torch.Generator) -> tuple[Tensor, dict[str, Tensor]]:
    world = torch.randint(0, len(worlds), (cfg.batch_worlds * cfg.scenes_per_world,), generator=g)
    image, visible = render(draw_layouts(worlds, world, g), worlds)
    blur = F.avg_pool2d(F.pad(image, (1, 1, 1, 1), "replicate"), 3, 1)      # generated pictures are softer
    image = torch.lerp(image, blur, torch.rand(len(world), 1, 1, 1, generator=g))
    loss = F.binary_cross_entropy_with_logits(net(image).float(), visible.sum(1, keepdim=True).clamp(0, 1))
    return loss, {"judge": loss}


def train(cfg: Config) -> Path:
    """Train one network, recorded in MLflow. Returns the path of its checkpoint."""
    torch.set_num_threads(cfg.run.threads or os.cpu_count())
    keep_freed_memory()
    torch.manual_seed(cfg.run.seed)
    g = torch.Generator().manual_seed(100 + cfg.run.seed)
    judge = cfg.model.kind == "judge"
    worlds = make_worlds(cfg.data.worlds, JUDGE_WORLDS if judge else TRAIN_WORLDS)
    val_worlds = make_worlds(12, VAL_WORLDS)
    net = build_model(cfg.model).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), cfg.train.lr, weight_decay=cfg.train.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: cosine_lr(step, cfg.train.warmup, cfg.train.steps))
    picture = cfg.model.kind == "field"

    def loss_of(which: Worlds, generator: torch.Generator) -> tuple[Tensor, dict[str, Tensor]]:
        with torch.autocast("cpu", torch.bfloat16, enabled=cfg.run.bfloat16):
            if judge:
                return judge_loss(net, which, cfg.data, generator)
            return training_loss(net, make_batch(which, cfg.data, generator, picture), cfg.train)

    path = Path(cfg.run.ckpt_dir) / f"{cfg.run_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with Run(cfg.run.tracking_uri, cfg.run_name, cfg.run.experiment, asdict(cfg), DESCRIPTIONS[cfg.model.kind],
             tags=[cfg.model.kind]) as run:
        run.add_model(cfg.model.kind, net)
        since = time.perf_counter()
        for step in range(cfg.train.steps):
            loss, terms = loss_of(worlds, g)
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), cfg.train.grad_clip)
            opt.step()
            schedule.step()
            last = step == cfg.train.steps - 1
            if step % cfg.train.log_every == 0 or last:
                run.log({"train/loss": loss.item(), "train/grad_norm": norm.item(),
                         "train/lr": schedule.get_last_lr()[0]}
                        | {f"train/{k}": v.item() for k, v in terms.items()}, step, cfg.train.steps)
            if (step and step % cfg.train.eval_every == 0) or last:
                with torch.no_grad():                                       # worlds never trained on
                    same = torch.Generator().manual_seed(0)
                    scores = [loss_of(val_worlds, same)[1] for _ in range(4)]
                means = {f"val/{k}": sum(s[k].item() for s in scores) / len(scores) for k in scores[0]}
                run.log(means, step)
                print(f"{cfg.run_name} step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in means.items())
                      + f" ({(time.perf_counter() - since) / (step + 1):.3f} s per step)", flush=True)
        torch.save({"model": asdict(cfg.model), "config": asdict(cfg), "state": net.state_dict()}, path)
    return path


def load_checkpoint(path: str | Path) -> nn.Module:
    """The network of a checkpoint written by `train`, in eval mode."""
    ckpt = torch.load(path, weights_only=True)
    net = build_model(ModelCfg(**ckpt["model"]))
    net.load_state_dict(ckpt["state"])
    return net.eval().requires_grad_(False)
