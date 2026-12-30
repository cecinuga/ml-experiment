"""Inference, start to end: a scene and a reference world go in, the scene in that world comes out.

    photo ─► entities ─► Enc_I ─► purpose ─► top-k ─► joint selection ─► chosen entities (world store)
                           │                                                  │
                           ├─► position, size, pose ─────────────────────► laid in place ─► Enc_T ─► z^t
                           │                                                                          │
                           └─► light, pose ─────────────────────────────────────────────────────────► WTM ─► latent of
                                                              each new entity ─► Decoder ─► recomposition ─► picture

The pixels of the input end at the first arrow. Neither the encoder nor the WTM nor the decoder ever gets them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .compose import Placement, extent, far_to_near, fit_frame, ground_plan, lay, windows
from .entities import Entities
from .light import lit, to_srgb, to_linear
from .matching import joint_selection, top_k
from .nets import corrected
from .pose import alignment
from .pretrained import LATENT_CHANNELS, STRIDE, Autoencoder
from .store import References, World
from .training import Networks, draw, prepare


@dataclass
class Drawing:
    """The new scene, and where everything went."""
    picture: Tensor                     # (3, H, W) sRGB in 0-1
    shapes: Tensor                      # (n, H, W) transparency of every new entity
    placement: Placement


@dataclass
class Choice:
    """Which entity of the world replaces each of the n entities of a scene."""
    chosen: Tensor                      # (n,) indices into the world
    candidates: Tensor                  # (n, k) the same for all candidates, the best purpose first
    similarity: Tensor                  # (n, k)


@dataclass
class Options:
    """What can be chosen at inference, without training."""
    k: int = 8                          # candidates per entity
    beta: float = 0.2                   # weight of "they appear together" against "it has the same purpose"
    beam: int = 32                      # width of the search; 1 = greedy
    # Where the entities are put together. "pixels": each is decoded, then they are stacked. "latent": they are stacked in
    # the latent space and decoded once, as the document says. Faster, and blurred along every outline
    # (README, "What went wrong first")
    recompose: str = "pixels"
    banned: list[int] = field(default_factory=list)     # entities of the world that must not be used


def match(purpose: Tensor, region: Tensor, world: World, options: Options) -> Choice:
    """Top-k by purpose, then the joint selection. purpose: (n, D) of all entities of a scene, from net.purpose."""
    allowed = region[:, None] == world.region[None]
    allowed[:, options.banned] = False
    if not allowed.any(1).all():
        raise ValueError(f"The world {world.name!r} has no entity of a kind this scene needs (objects or regions).")
    similarity, candidates = top_k(purpose, world.purpose, allowed, options.k)
    pick = joint_selection(similarity, world.kind[candidates], world.compat, options.beta, options.beam)
    return Choice(candidates.gather(1, pick[:, None])[:, 0], candidates, similarity)


@torch.inference_mode()
def redraw(net: Networks, autoencoder: Autoencoder, e: Entities, labels: np.ndarray, new: References,
           placement: Placement | None = None, recompose: str = "pixels") -> Drawing:
    """Enc_T, the WTM, the Decoder and the recomposition: every entity gives its place, light and pose to a reference.

    placement: where the references go, if not where `place_references` puts them. recompose: see Options."""
    if recompose not in ("pixels", "latent"):
        raise ValueError(f'recompose must be "pixels" or "latent", not {recompose!r}')
    late = recompose == "latent"
    placement = placement or place_references(net, e, new)
    grid, device = labels.shape[0] // STRIDE, autoencoder.device
    on = Placement(placement.frame.to(device), placement.mirror.to(device), placement.turn.to(device))
    value, old_pose, light, pose, region = (x.to(device) for x in (new.value, new.pose, e.light, e.pose, e.region))
    zoom = 1 if late else STRIDE                        # pixels per cell of a layer
    layers = torch.zeros(len(e), LATENT_CHANNELS if late else 3, grid * zoom, grid * zoom, device=device)
    shapes = torch.zeros(len(e), *labels.shape, device=device)
    plan = ground_plan(labels, (e.region.nonzero()[:, 0] + 1).tolist(), 1)
    cover = torch.tensor([1.0, 1.0, 0.0, 0.0]).repeat(len(e), 1)                # nothing more for an object, but
    cover[e.region] = torch.from_numpy(extent(plan))    # a region goes on behind objects, and beyond its own frame
    size, origin = windows(on, grid, cover.to(device))
    for s in size.unique().tolist():                    # entities whose windows have one size are drawn together
        i = (size == s).nonzero()[:, 0]
        task, laid = prepare(autoencoder, value[i].float() / 255, old_pose[i], on[i], light[i], pose[i], region[i], s,
                             origin[i], grid)
        ground = region[i, None, None, None]            # the network never saw a region beyond its frame: that is more edge
        task = replace(task, mask=torch.where(ground, 1.0, task.mask), q=torch.where(ground, task.q.clamp(-1, 1), task.q))
        latent, change = draw(net, task, autoencoder.half)
        drawn = latent if late else to_linear(autoencoder.decode(latent).clamp(0, 1))
        for n, one, mask in zip(i.tolist(), drawn, corrected(laid[:, 3:], change).clamp(0, 1)[:, 0]):
            _window(layers[n], origin[n], s, zoom).copy_(one)
            _window(shapes[n], origin[n], s, STRIDE).copy_(mask)
    shapes[region] = torch.from_numpy(plan).to(device)
    if late:
        coarse = F.avg_pool2d(shapes[:, None], STRIDE)[:, 0]
        picture = autoencoder.decode(stack(layers, coarse, e)[None])[0].clamp(0, 1)
    else:
        picture = to_srgb(stack(layers, shapes, e))
    return Drawing(picture.cpu(), shapes.cpu(), placement)


def _window(maps: Tensor, origin: Tensor, size: int, zoom: int) -> Tensor:
    """The part of (..., H, W) maps in a window of `size` cells whose corner is the cell `origin` = (x, y)."""
    x, y = (origin * zoom).tolist()
    return maps[..., y:y + size * zoom, x:x + size * zoom]


def place_references(net: Networks, e: Entities, new: References) -> Placement:
    """Bring each reference into the pose, the place and the size of the entity it replaces."""
    if net.align:
        mirror, turn = alignment(new.pose, e.pose)
    else:
        mirror, turn = torch.zeros_like(e.region), torch.zeros(len(e))
    return fit_frame(new.value[:, 3:].float() / 255, mirror, turn, e.box, e.frame, e.region)


def stack(layers: Tensor, shapes: Tensor, e: Entities) -> Tensor:
    """Scene recomposition. layers: (n, C, H, W). Regions side by side, then the objects on top, from far to near."""
    regions, objects = e.region.nonzero()[:, 0], (~e.region).nonzero()[:, 0]
    weight = shapes[regions][:, None]
    out = (layers[regions] * weight).sum(0) / weight.sum(0).clamp_min(1e-6)
    for n in objects[far_to_near(e.box[objects])].tolist():
        out = torch.lerp(out, layers[n], shapes[n])
    return out


@torch.inference_mode()
def decode(autoencoder: Autoencoder, latent: Tensor) -> Tensor:
    """(S, 16, g, g) -> (S, 3, H, W) sRGB in 0-1."""
    return autoencoder.decode(latent).clamp(0, 1).cpu()


@torch.inference_mode()
def paste(e: Entities, labels: np.ndarray, new: References, placement: Placement) -> Tensor:
    """The baseline: the same references in the same places without a network. (3, H, W) sRGB.

    The cut-outs get the input's light in closed form and are pasted at full resolution."""
    side = labels.shape[0]
    laid, q = lay(new.value.float() / 255, placement, torch.zeros(len(e), 2, dtype=torch.long), side, side)
    shapes = laid[:, 3] * (q.abs().amax(1) <= 1)
    shapes[e.region] = torch.from_numpy(ground_plan(labels, (e.region.nonzero()[:, 0] + 1).tolist(), 1))
    return to_srgb(stack(to_linear(lit(laid[:, :3], e.light, q.clamp(-1, 1))), shapes, e))
