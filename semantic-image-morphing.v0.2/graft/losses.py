"""What "A with the appearance of B" means, in numbers. No loss needs a label, and only one needs a known answer.

    looks like B     each place has the features of the cell of B that was copied there (`copied`); every patch has a
                     twin somewhere in B, and every patch of B has one in the picture (`textures`); the colours have
                     B's mean and covariance (`colours`)
    built like A     two places that look alike in A look alike in the picture, and two that differ, differ (`shape`)

The last one is the trick that keeps a car a car in fur. It never compares the picture with A. It compares how the
places of the picture relate to *each other* with how the places of A do, and that does not change when all of them
change their material (Kolkin et al., 2019).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .features import Maps, grid
from .matching import copy

COPIED = ("relu3_1", "relu3_2", "relu3_3")
TEXTURES = ("relu1_2", "relu2_2", "relu3_3", "relu4_2")
SAME = ("relu1_2", "relu2_2", "relu3_3", "relu4_3")
PLACES = 400                # of the picture whose mutual similarities are compared, drawn anew every time
PATCHES = 1024, 2048        # of the picture and of B that look for a twin


def angle(a: Tensor, b: Tensor) -> Tensor:
    """1 - cosine between the feature vectors at each place of two maps (N, C, H, W), averaged: 0 = same direction."""
    return (1 - F.cosine_similarity(a, b, dim=1)).mean()


def copied(maps_y: Maps, maps_b: Maps, chosen: Tensor) -> Tensor:
    return sum(angle(maps_y[n], copy(maps_b[n], chosen, grid(maps_y))) for n in COPIED)


def _sample(m: Tensor, count: int) -> Tensor:
    """(N, C, H, W) -> (N, at most count, C), unit vectors of random places."""
    rows = m.flatten(2)
    return F.normalize(rows[:, :, torch.randperm(rows.shape[2])[:count]].transpose(1, 2), dim=2)


def textures(maps_y: Maps, maps_b: Maps) -> Tensor:
    """The relaxed earth mover's distance of STROTSS, summed over four depths: the mean distance from each patch to its
    nearest one on the other side, and the worse of the two directions. One direction alone could be satisfied by
    painting everything with the single easiest patch of B."""
    total = 0
    for name in TEXTURES:
        y, b = _sample(maps_y[name], PATCHES[0]), _sample(maps_b[name], PATCHES[1])
        cost = 1 - y @ b.transpose(1, 2)
        total = total + torch.maximum(cost.amin(2).mean(1), cost.amin(1).mean(1)).mean()
    return total


def colours(y: Tensor, b: Tensor) -> Tensor:
    """Pictures (N, 3, H, W): the distance between their mean colours and between the covariances of their colours."""
    y, b = y.flatten(2), b.flatten(2)
    mean_y, mean_b = y.mean(2, keepdim=True), b.mean(2, keepdim=True)
    spread = [(p - m) @ (p - m).transpose(1, 2) / p.shape[2] for p, m in ((y, mean_y), (b, mean_b))]
    return (mean_y - mean_b).abs().sum((1, 2)).mean() + (spread[0] - spread[1]).abs().sum((1, 2)).mean()


def shape(maps_y: Maps, maps_a: Maps) -> Tensor:
    """(N,) mean difference between the self-similarities of two pictures: the cosines between the deep features of
    400 random places, all with all."""
    f_y, f_a = maps_y["relu4_3"].flatten(2), maps_a["relu4_3"].flatten(2)
    places = torch.randperm(f_y.shape[2])[:PLACES]
    y, a = (F.normalize(f[:, :, places].transpose(1, 2), dim=2) for f in (f_y, f_a))
    return (y @ y.transpose(1, 2) - a @ a.transpose(1, 2)).abs().mean((1, 2))


def same_photo(y: Tensor, maps_y: Maps, truth: Tensor, maps_truth: Maps) -> Tensor:
    """The answer is known, because A and B are two crops of one photo: absolute error, and the angles of features."""
    return 4 * (y - truth).abs().mean() + sum(angle(maps_y[n], maps_truth[n]) for n in SAME)
