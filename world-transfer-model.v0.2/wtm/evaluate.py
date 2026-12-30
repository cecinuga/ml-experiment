"""Does the architecture do what the document says? One measurement for each claim, on photos no network trained on.

    rebuild      an entity can be put back together from its two representations
    obey         the light and the pose of the place are respected, although the network could ignore them
    matching     purposes find the entity with the same job in another world, without labels
    selection    choosing all entities together keeps their relations, choosing them one by one does not
    worlds       a prompt, in words or as a picture, finds the world
    arrival      the result looks like the world it was sent to

Names and captions appear here and nowhere else in the package: they judge, they do not teach.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
import torch
from torch import Tensor

from .compose import Placement, far_to_near, lay
from .config import TransferCfg
from .data import Photos
from .light import DARK, fit_plane, grid, log_luma, to_linear
from .matching import joint_selection, top_k
from .pipeline import Options, decode, match, paste, redraw
from .pose import alignment, pose_error, pose_of
from .pretrained import Appearance, Autoencoder
from .store import WORD, References, World, albedo, choose_world, together
from .training import Networks, perturb

# What each thing is for, written down before the first run. COCO's own groups, but for the ground: a road, a meadow and
# a floor all carry who stands on them.
JOBS = {
    "person": "person",
    "vehicle": "bicycle, car, motorcycle, airplane, bus, train, truck, boat",
    "street furniture": "traffic light, fire hydrant, stop sign, parking meter, bench",
    "animal": "bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe",
    "carried": "backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, "
               "skateboard, surfboard, tennis racket",
    "shelter": "bridge, house, roof, tent, building",
    "plant": "flower, tree",
    "ground": "wood floor, floor, grass, gravel, platform, playing field, railroad, road, sand, snow, pavement, dirt",
    "barrier": "net, fence, brick wall, stone wall, tile wall, wood wall, wall",
    "water": "river, sea, water",
    "sky": "sky",
    "height": "mountain, rock",
}
JOB_OF = {name: i for i, names in enumerate(JOBS.values()) for name in names.split(", ")}


def jobs(names: list[str]) -> Tensor:
    """(N,) index into JOBS, -1 for a name that is in none (most of LVIS's)."""
    return torch.tensor([JOB_OF.get(n, -1) for n in names])


def full_scenes(photos: Photos, least_objects: int = 2) -> list[int]:
    """The scenes with a region to stand on and at least so many objects."""
    e, n = photos.entities, len(photos.world)
    regions = torch.bincount(e.scene[e.region], minlength=n)
    objects = torch.bincount(e.scene[~e.region], minlength=n)
    return ((regions > 0) & (objects >= least_objects)).nonzero()[:, 0].tolist()


@torch.inference_mode()
def rebuild(net: Networks, autoencoder: Autoencoder, photos: Photos, scenes: list[int], damage: float) -> dict[str, float]:
    """Every scene is taken apart, its entities are turned, mirrored and damaged, and it is put together again.

    Mean absolute error of the sRGB colours on the pixels of objects and of regions, for the network with both kinds of
    recomposition, for pasting the same cut-outs, for the photo after the autoencoder alone, and for the pasted picture
    after it. That last one is what a perfect network could reach: the closed form, seen through the same decoder."""
    g, rows = torch.Generator().manual_seed(0), defaultdict(list)
    for s in scenes:
        e, cut = photos.scene(s)
        truth = torch.from_numpy(cut.image).permute(2, 0, 1).float() / 255
        rgba, pose = perturb(albedo(e.crop, e.light, e.region).float() / 255, e.pose, e.region, TransferCfg(damage=damage), g)
        new = References((rgba * 255).round().clamp(0, 255).byte(), pose)
        mirror, turn = alignment(pose, e.pose) if net.align else (torch.zeros_like(e.region), torch.zeros(len(e)))
        home = Placement(e.frame, mirror & ~e.region, torch.where(e.region, 0.0, turn))
        pasted = paste(e, cut.labels, new, home)
        pictures = {"network": redraw(net, autoencoder, e, cut.labels, new, home).picture,
                    "network, stacked as latents": redraw(net, autoencoder, e, cut.labels, new, home, "latent").picture,
                    "paste": pasted,
                    "paste, autoencoded": decode(autoencoder, autoencoder.encode(pasted[None]))[0],
                    "autoencoder": decode(autoencoder, photos.latent[s:s + 1].float())[0]}
        labels = torch.from_numpy(cut.labels.astype(np.int64))
        kind = torch.cat([torch.tensor([0]), torch.where(e.region, 2, 1)])[labels]
        for name, picture in pictures.items():
            gap = (picture - truth).abs().mean(0)
            for number, where in ((1, "objects"), (2, "regions")):
                if (kind == number).any():
                    rows[f"{name}/{where}"].append(gap[kind == number].mean().item())
    return {k: float(np.mean(v)) for k, v in rows.items()}


@torch.inference_mode()
def obey(net: Networks, autoencoder: Autoencoder, photos: Photos, scenes: list[int], purpose: Tensor,
         worlds: dict[str, World], options: Options, look: Appearance | None = None,
         rivals: dict[str, World] | None = None) -> dict[str, float]:
    """Send scenes to every other world and measure the new objects in the picture.

    level and slope: how far the light on an object is from the light of its place (natural logarithms). The reference
    values come from the pasted picture, whose light is exact by construction. pose: pose_error of the new outlines, and
    of the references as they stood in their own photos. redrawn: how much the network changed an outline, as a share of
    its area; a pose can also be faked, with paint beside the object. arrival: share of the pictures that look more like the
    world they were sent to than like any of the `rivals` (default: `worlds`), for the network, the paste baseline and
    the input."""
    rows, homes, rivals = defaultdict(list), list(worlds.values()), list((rivals or worlds).values())
    for s in scenes:
        e, cut = photos.scene(s)
        mine = purpose[photos.entities.scene == s]
        for world in homes:
            if world.name == photos.worlds[photos.world[s]]:
                continue
            new = world.pick(match(mine, e.region, world, options).chosen)
            d = redraw(net, autoencoder, e, cut.labels, new)
            picture, wanted = d.picture, paste(e, cut.labels, new, d.placement)
            objects = (~e.region).nonzero()[:, 0]
            seen = visible(d.shapes, objects[far_to_near(e.box[objects])])[objects]
            big = seen.sum((1, 2)) > 200                            # pixels: the light on a dot can't be read
            if big.any():
                q = grid(*cut.labels.shape, picture)
                logs = [to_linear(x)[None].expand(int(big.sum()), -1, -1, -1) for x in (picture, wanted)]
                weight = seen[big]
                mass = weight.sum((1, 2))[:, None]
                level = [(x.clamp_min(DARK).log() * weight[:, None]).sum((2, 3)) / mass for x in logs]
                scale = e.frame[objects[big], 2:]
                own = (q[None] / 2 + 0.5 - e.frame[objects[big], :2, None, None]) / scale[:, :, None, None]
                slope = [fit_plane(log_luma(x), weight, own)[1] for x in logs]
                rows["level"] += (level[0] - level[1]).abs().mean(1).tolist()
                rows["slope"] += (slope[0] - slope[1]).abs().mean(1).tolist()
            q = grid(*d.shapes.shape[1:], d.shapes).expand(len(objects), -1, -1, -1)
            rows["pose"] += pose_error(pose_of(d.shapes[objects][:, None], q), e.pose[objects]).tolist()
            side, corner = len(cut.labels), torch.zeros(len(objects), 2, dtype=torch.long)
            mask = lay(new.value[objects].float() / 255, d.placement[objects], corner, side, side)[0][:, 3]
            rows["redrawn"] += ((d.shapes[objects] - mask).abs().sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).tolist()
            rows["pose/as found"] += pose_error(new.pose[objects], e.pose[objects]).tolist()
            if look is not None:
                truth = torch.from_numpy(cut.image).permute(2, 0, 1).float() / 255
                for name, x in (("network", picture), ("paste", wanted), ("input", truth)):
                    rows[f"arrival/{name}"].append(choose_world(rivals, look=look(x[None])[0])[0][0] == world.name)
    return {k: float(np.mean(v)) for k, v in rows.items()}


def visible(shapes: Tensor, order: Tensor) -> Tensor:
    """(n, H, W) bool: the pixels an entity covers and no nearer object does. order: the objects, from far to near."""
    seen, hidden = torch.zeros_like(shapes, dtype=torch.bool), torch.zeros_like(shapes[0], dtype=torch.bool)
    for n in order.flip(0).tolist():
        seen[n] = (shapes[n] > 0.5) & ~hidden
        hidden |= seen[n]
    return seen


def matching(query: Photos, query_purpose: Tensor, store: Photos, store_purpose: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """For every entity of `query` and every *other* world of `store`: does the best match have the same job?

    Returns the (Q, W) hits, nan where a world has fewer than 1% entities of that job, and the same for a random pick."""
    a, b = jobs(query.entities.names), jobs(store.entities.names)
    home, away = query.world[query.entities.scene], store.world[store.entities.scene]
    hits, luck = (np.full((len(a), len(store.worlds)), np.nan) for _ in range(2))
    for w, name in enumerate(store.worlds):
        for region in (False, True):
            keys = ((away == w) & (store.entities.region == region) & (b >= 0)).nonzero()[:, 0]
            share = torch.bincount(b[keys], minlength=len(JOBS)) / max(len(keys), 1)
            asks = (query.entities.region == region) & (a >= 0)
            asks &= torch.tensor([n != name for n in query.worlds])[home]
            asks = (asks & (share[a.clamp_min(0)] >= 0.01)).nonzero()[:, 0]
            best = (query_purpose[asks] @ store_purpose[keys].T).argmax(1)
            hits[asks, w] = (b[keys][best] == a[asks]).float()
            luck[asks, w] = share[a[asks]]
    return hits, luck


def paired_gain(a: np.ndarray, b: np.ndarray, scene: Tensor, rounds: int = 2000) -> tuple[float, float, float]:
    """Mean of a - b over (Q, W) hits, and its 95% interval when whole scenes are drawn again (bootstrap)."""
    n = int(scene.max()) + 1
    gap = np.bincount(scene, np.nansum(a - b, 1), n)
    count = np.bincount(scene, (~np.isnan(a)).sum(1), n)
    pick = np.random.default_rng(0).integers(0, n, (rounds, n))
    means = gap[pick].sum(1) / count[pick].sum(1)
    return (gap.sum() / count.sum(), *np.quantile(means, [0.025, 0.975]))


def selection(photos: Photos, purpose: Tensor, worlds: dict[str, World], store: Photos, options: Options,
              scenes: list[int]) -> dict[str, float]:
    """What the joint selection changes, with names as the judge.

    together: do the chosen things appear together in real photos of that world? Mean pointwise mutual information of
    their *names*, counted in `store`. similarity: what it costs in purpose. recovered: scenes are matched with their own
    world, where the right answer is known: share of the objects that get an entity with their own name."""
    counts = {w: name_table(store, w) for w in worlds}
    rows = defaultdict(list)
    for s in sorted(set(scenes) & set(full_scenes(photos))):
        here = photos.entities.scene == s
        e, mine, home = photos.entities[here], purpose[here], photos.worlds[photos.world[s]]
        real = pair_mean([counts[home][0].get(n, -1) for n in e.names], counts[home][1])
        rows["together/real photos"].append(real)
        for name, world in worlds.items():
            choice = match(mine, e.region, world, options)
            index, table = counts[name]
            got = [world.names[c] for c in choice.chosen.tolist()]
            if name == home:
                objects = (~e.region).tolist()
                rows["recovered"] += [a == b for a, b, o in zip(e.names, got, objects) if o]
                continue
            rows["together"].append(pair_mean([index.get(n, -1) for n in got], table))
            rows["similarity"].append((mine * world.purpose[choice.chosen]).sum(1).mean().item())
    return {k: float(np.nanmean(v)) for k, v in rows.items()}


def name_table(photos: Photos, world: str) -> tuple[dict[str, int], Tensor]:
    """The names that at least 5 photos of a world have, and how much each two of them appear together (-1 to 1)."""
    e = photos.entities
    mine = (photos.world[e.scene] == photos.worlds.index(world)).nonzero()[:, 0]
    _, scene = torch.unique(e.scene[mine], return_inverse=True)
    names = [e.names[i] for i in mine.tolist()]
    photos_with = defaultdict(set)
    for n, s in zip(names, scene.tolist()):
        photos_with[n].add(s)
    index = {n: i for i, n in enumerate(sorted(n for n, s in photos_with.items() if len(s) >= 5))}
    kept = torch.tensor([n in index for n in names])
    return index, together(torch.tensor([index[n] for n in names if n in index]), scene[kept], len(index))


def pair_mean(kinds: list[int], table: Tensor) -> float:
    """Mean of table[i, j] over the pairs of a scene; nan with fewer than two known kinds."""
    known = torch.tensor([k for k in kinds if k >= 0])
    if len(known) < 2:
        return math.nan
    i, j = torch.triu_indices(len(known), len(known), 1)
    return table[known[i], known[j]].mean().item()


def exactness(photos: Photos, purpose: Tensor, worlds: dict[str, World], options: Options, scenes: list[int],
              limit: int = 5_000) -> float:
    """Share of the scenes in which the beam search finds the best of all k^n combinations, where k^n <= limit."""
    found = []
    for s in sorted(set(scenes) & set(full_scenes(photos))):
        here = photos.entities.scene == s
        e, mine = photos.entities[here], purpose[here]
        if options.k ** len(e) > limit:
            continue
        for world in worlds.values():
            allowed = e.region[:, None] == world.region[None]
            similarity, candidates = top_k(mine, world.purpose, allowed, options.k)
            kind = world.kind[candidates]
            picks = [joint_selection(similarity, kind, world.compat, options.beta, b) for b in (options.beam, limit)]
            a, b = (total(similarity, kind, world.compat, options.beta, p) for p in picks)
            found.append(a >= b - 1e-5)
    return float(np.mean(found)) if found else math.nan


def total(similarity: Tensor, kind: Tensor, compat: Tensor, beta: float, pick: Tensor) -> float:
    """The objective of the joint selection for one choice."""
    rows, n = torch.arange(len(pick)), len(pick)
    i, j = torch.triu_indices(n, n, 1)
    kinds = kind[rows, pick]
    return (similarity[rows, pick].sum() + beta * 2 / max(n - 1, 1) * compat[kinds[i], kinds[j]].sum()).item()


def prompts(photos: Photos, worlds: dict[str, World], giveaways: dict[str, list[str]]) -> dict[str, float]:
    """Share of the prompts that find their world: single captions, and pictures.

    The dataset put a photo into a world because of certain words, so those (`giveaways`) are taken out first."""
    rows, homes = defaultdict(list), list(worlds.values())
    for s, line in enumerate(photos.lines):
        home = photos.worlds[photos.world[s]]
        if home not in worlds:
            continue
        rows["picture"].append(choose_world(homes, look=photos.look[s])[0][0] == home)
        for caption in line["captions"]:
            told = [w for w in WORD.findall(caption.lower())]
            plain = re.sub(r"\b(" + "|".join(sum(giveaways.values(), [])) + r")\b", " ", " ".join(told))
            for name, text in (("caption", " ".join(told)), ("caption without its giveaway", plain)):
                try:
                    rows[name].append(choose_world(homes, text)[0][0] == home)
                except ValueError:
                    rows[name].append(False)
    return {k: float(np.mean(v)) for k, v in rows.items()}
