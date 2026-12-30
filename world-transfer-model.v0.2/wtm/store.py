"""The world store: a world is data outside the weights. A new world is a new file, not a training.

A world holds, for each of its entities, the *key* (its purpose) and the *value* (z^t, its colours and shape), and for
the world as a whole which kinds of entities appear together, and what it is like in words and in pictures, so that a
prompt can find it. Kinds are clusters of purposes: no one names them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .compose import fill_holes
from .data import Photos
from .light import unlit
from .purpose import Purpose

KINDS = 16                              # clusters of purposes in a world
WORD = re.compile(r"[a-z]+")


@dataclass
class References:
    """What replaces the n entities of a scene, one for each: all that is drawn comes from here."""
    value: Tensor                       # (n, 4, K, K) uint8: colours without light, and mask
    pose: Tensor                        # (n, 3)


@dataclass
class World:
    """A reference world with M entities."""
    name: str
    purpose: Tensor                     # (M, D) keys, unit length
    # (M, 4, K, K) uint8: colours and shape, light taken away and holes filled. Pixels and not z^t, because a latent
    # can't be resized: the TransformEncoder reads an entity once it is known how large it will be
    value: Tensor
    pose: Tensor                        # (M, 3): how it stood in its own photo
    region: Tensor                      # (M,) bool
    kind: Tensor                        # (M,) which cluster of purposes
    compat: Tensor                      # (KINDS, KINDS), -1 (never together) to 1 (always)
    look: Tensor                        # (1280,) mean look of its photos: the key for picture prompts
    words: dict[str, float]             # share of its captions that use a word: the key for text prompts
    names: list[str]                    # for people: no choice depends on them

    def pick(self, chosen: Tensor) -> References:
        """The entities `chosen`, (n,) indices."""
        return References(self.value[chosen], self.pose[chosen])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(asdict(self), path)

    @classmethod
    def load(cls, path: Path) -> "World":
        return cls(**torch.load(path, weights_only=True))


def k_means(x: Tensor, k: int, generator: torch.Generator, rounds: int = 25) -> Tensor:
    """(N,) cluster of each row of (N, D) unit vectors, from centres spread out by farthest-point sampling."""
    centres = x[torch.randint(len(x), (1,), generator=generator)]
    while len(centres) < min(k, len(x)):
        centres = torch.cat([centres, x[(x @ centres.T).amax(1).argmin()][None]])
    for _ in range(rounds):
        label = (x @ centres.T).argmax(1)
        total = torch.zeros_like(centres).index_add_(0, label, x)
        centres = torch.where(total.norm(dim=1, keepdim=True) > 0, F.normalize(total, dim=1), centres)
    return (x @ centres.T).argmax(1)


def together(kind: Tensor, scene: Tensor, kinds: int) -> Tensor:
    """How much two kinds appear in the same photo: normalised pointwise mutual information, -1 to 1.

    log(p(a, b) / p(a) p(b)) / -log p(a, b), with half a photo added to every count so that no pair is impossible."""
    scenes = int(scene.max()) + 1
    there = torch.zeros(scenes, kinds).index_put_((scene, kind), torch.ones(len(kind)))
    both = (there.T @ there + 0.5) / (scenes + 1)
    alone = (there.sum(0) + 0.5) / (scenes + 1)
    twice = torch.zeros(scenes, kinds).index_put_((scene, kind), torch.ones(len(kind)), accumulate=True) > 1
    both.diagonal().copy_((twice.sum(0) + 0.5) / (scenes + 1))      # a kind goes with itself if it comes in numbers
    return ((both / (alone[:, None] * alone[None])).log() / -both.log()).clamp(-1, 1)


def albedo(crop: Tensor, light: Tensor, region: Tensor) -> Tensor:
    """(N, 4, K, K) uint8 cut-outs -> the same without their light: what the TransformEncoder may see of an entity.

    An object keeps its mask, and its colours are spread over the holes. A region has no outline of its own, it takes that
    of its place: its surface already covers the canvas, and so does its mask."""
    rgba = crop.float() / 255
    bare = unlit(rgba[:, :3], light)
    bare = torch.where(region[:, None, None, None], bare, fill_holes(torch.cat([bare, rgba[:, 3:]], 1)))
    mask = torch.where(region[:, None, None, None], 255, crop[:, 3:])
    return torch.cat([(bare * 255).round().clamp(0, 255).byte(), mask], 1)


@torch.no_grad()
def build_worlds(photos: Photos, purpose: Purpose, per_world: int = 400, seed: int = 0) -> dict[str, World]:
    """A world out of each group of photos.

    Which kinds go together is counted on all their entities. As references only whole ones are kept, not cut by the
    border of their photo, at most `per_world`, those that cover the most; at least a quarter of the places go to regions."""
    e, out = photos.entities, {}
    keys = purpose(e)
    home = photos.world[e.scene]
    words = caption_words(photos)
    for number, name in enumerate(photos.worlds):
        mine = (home == number).nonzero()[:, 0]
        kind = k_means(keys[mine], KINDS, torch.Generator().manual_seed(seed))
        _, scene = torch.unique(e.scene[mine], return_inverse=True)
        area = e.frame[mine, 2:].prod(1) * e.crop[mine, 3].float().mean((1, 2))
        regions = (e.region[mine]).nonzero()[:, 0]
        objects = (~e.region[mine] & e.whole[mine]).nonzero()[:, 0]
        regions = regions[area[regions].argsort(descending=True)][:max(per_world // 4, per_world - len(objects))]
        objects = objects[area[objects].argsort(descending=True)][:per_world - len(regions)]
        kept = torch.cat([objects, regions])
        part = e[mine[kept]]
        value = torch.cat([albedo(part.crop[i], part.light[i], part.region[i]) for i in torch.arange(len(part)).split(64)])
        out[name] = World(name, keys[mine[kept]].clone(), value, part.pose.clone(), part.region.clone(),
                          kind[kept].clone(), together(kind, scene, KINDS),
                          photos.look[photos.world == number].float().mean(0), words[name], part.names)
    return out


def caption_words(photos: Photos) -> dict[str, dict[str, float]]:
    """For each world the share of its captions that use each word (words of a single caption are left out)."""
    counts, captions = {w: Counter() for w in photos.worlds}, Counter()
    for number, line in zip(photos.world.tolist(), photos.lines):
        for caption in line["captions"]:
            counts[photos.worlds[number]].update(set(WORD.findall(caption.lower())))
            captions[photos.worlds[number]] += 1
    return {w: {word: n / captions[w] for word, n in c.items() if n > 1} for w, c in counts.items()}


def choose_world(worlds: list[World], text: str = "", look: Tensor | None = None) -> list[tuple[str, float]]:
    """Rank worlds by the cosine similarity between their key and a prompt: a text, or the (1280,) look of a picture.

    Text: tf-idf. A word counts by how much rarer it is in some worlds than in others, so "a" and "with" say nothing.
    It only knows words that captions of these worlds use. Pictures: the mean of all worlds is taken away first,
    because every photo looks a bit like every other."""
    if look is not None:
        keys = torch.stack([w.look for w in worlds])
        middle = keys.mean(0)
        scores = F.cosine_similarity(keys - middle, look.float()[None] - middle).tolist()
    else:
        asked = set(WORD.findall(text.lower()))
        vocabulary = sorted(asked & set().union(*(w.words for w in worlds)))
        if not vocabulary:
            raise ValueError(f"No caption of these worlds uses a word of {text!r}. Try other words, or a picture.")
        share = np.array([[w.words.get(v, 0.0) for v in vocabulary] for w in worlds])
        rarity = np.log(share.max(0) / np.maximum(share.mean(0), 1e-9))
        length = np.array([math.sqrt(sum(s * s for s in w.words.values())) for w in worlds])
        scores = ((share * rarity).sum(1) / length / max(np.linalg.norm(rarity), 1e-9)).tolist()
    return sorted(((w.name, float(s)) for w, s in zip(worlds, scores)), key=lambda t: -t[1])
