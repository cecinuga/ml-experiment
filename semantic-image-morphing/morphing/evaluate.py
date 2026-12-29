"""The quality check of docs/specification.md, section 7.6, in numbers.

It asks two things of a trained network. Do the ends of a morph look like the photos? And is the middle a picture of
its own, or only the two ends printed on top of each other? Nobody knows what the picture between a car and a dog
should be, so the second question has no error to measure. Four symptoms stand in for it, each with a known value for
the plain cross-fade, the baseline without a network:

novelty     how much of the middle no mix of the known pictures explains: the two ends, and the picture of the origin.
            With a decoder that only adds up patterns, every path gives such a mix. So a cross-fade scores 0, and so does
            any path through a linear decoder: this measures what the network's curvature is worth
strangeness kernel distance (after KID, Binkowski et al., 2018) from the middles to pictures the decoder draws for
            photos, on VGG16 features, over the distance between its cars and its dogs: at 1 the middles are as far
            from the pictures as a car is from a dog
sharpness   edges in the middle against those of the ends. Averaging unrelated pictures keeps 1 / sqrt(2) = 0.71
jump        the largest step between neighbouring frames, as a share of the whole way. Equal steps score 1 / steps

All of them compare pictures from the same decoder, the cross-fade being one of two *reconstructions*. Otherwise the
blur of the decoder would count against the morph and not against the cross-fade.

A second cross-fade keeps the contrast: it walks the arc of `slerp`, but between the pixels. It tells what of slerp's
advantage is the network, and what is only that averages are pale.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn

from stwm_utils.metrics import psnr, ssim

from .interpolate import PATHS, slerp
from .losses import IMAGENET_MEAN, IMAGENET_STD, kl_per_dimension
from .model import BetaVAE

BATCH = 125
STEPS = 9                   # intervals of the path whose smoothness is measured: the 10 frames of the specification


class Look(nn.Module):
    """What a picture shows, as 512 numbers: VGG16's last feature map, averaged over the picture."""

    def __init__(self, pretrained: bool = True) -> None:
        """pretrained: torchvision's ImageNet weights (528 MB, downloaded once). False = random ones, for tests."""
        from torchvision.models import VGG16_Weights, vgg16

        super().__init__()
        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[:, None, None])
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[:, None, None])
        self.eval().requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        """Pictures (N, 3, S, S) in [-1, 1] -> (N, 512)."""
        return in_batches(lambda b: self.features(((b + 1) / 2 - self.mean) / self.std).mean((2, 3)), x)


def in_batches(function: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """function(x), computed BATCH rows at a time to bound the memory."""
    return torch.cat([function(x[i:i + BATCH]) for i in range(0, len(x), BATCH)])


def kernel_distance(a: Tensor, b: Tensor) -> float:
    """The unbiased squared MMD between two sets of features (N, d) and (M, d), with the kernel (cos + 1)^3. About 0
    when both come from the same distribution (it can be slightly negative), larger as they differ.

    KID has the same kernel on a.b / d. A few pictures with loud features then decide the sum: over four draws of 250
    pairs of training photos the score of the same network varied by 32%, and by 12% with the cosine."""
    a, b = (nn.functional.normalize(x.double()) for x in (a, b))

    def kernel(x: Tensor, y: Tensor) -> Tensor:
        return (x @ y.T + 1) ** 3

    n, m = len(a), len(b)
    aa, bb = kernel(a, a), kernel(b, b)
    return ((aa.sum() - aa.trace()) / (n * (n - 1)) + (bb.sum() - bb.trace()) / (m * (m - 1))
            - 2 * kernel(a, b).mean()).item()


def edge_strength(x: Tensor) -> Tensor:
    """(N,) root mean square difference between neighbouring pixels of pictures (N, 3, S, S)."""
    across, along = x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]
    return ((across.square().mean((1, 2, 3)) + along.square().mean((1, 2, 3))) / 2).sqrt()


def novelty(middle: Tensor, known: list[Tensor]) -> Tensor:
    """(N,) share of the variance of each picture (N, 3, S, S) that is left after the best mix of the `known` pictures,
    (N, 3, S, S) each, and a constant."""
    y, *sources = (x.flatten(1).double() for x in (middle, *known))
    y, *sources = (x - x.mean(1, keepdim=True) for x in (y, *sources))
    sources = torch.stack(sources, 2)                                       # (N, pixels, known)
    mix = torch.linalg.lstsq(sources, y[..., None]).solution
    return ((y - (sources @ mix)[..., 0]).square().sum(1) / y.square().sum(1)).float()


def largest_jump(frames: Tensor) -> Tensor:
    """(N,) the largest step between neighbouring frames of N morphs, (frames, N, 3, S, S), over the sum of the steps."""
    steps = (frames[1:] - frames[:-1]).square().mean((2, 3, 4)).sqrt()      # (frames - 1, N)
    return steps.amax(0) / steps.sum(0)


@torch.inference_mode()
def rebuild(net: BetaVAE, x: Tensor) -> Tensor:
    """Photos (N, 3, S, S) in [-1, 1] after the network, from their mean codes: the ends of a morph."""
    return in_batches(lambda b: net.decode(net.encode(b)[0]), x)


def principal_components(photos: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """The classical method with a code of `count` numbers: the mean of (N, 3, S, S) photos, (P,), and the directions
    in which they and their mirror images differ most, (P, count) with P = 3 S^2. Solved, not trained.

    No other linear code loses less squared error. Its decoder is a sum, so its morphs are cross-fades
    of its reconstructions."""
    rows = torch.cat([photos, photos.flip(3)]).flatten(1)
    mean = rows.mean(0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        _, _, basis = torch.pca_lowrank(rows.sub_(mean), count, center=False, niter=4)
    return mean, basis


def rebuild_linear(mean: Tensor, basis: Tensor, x: Tensor) -> Tensor:
    """Photos (N, 3, S, S) after the code of `principal_components`."""
    rows = x.flatten(1) - mean
    return (rows @ basis @ basis.T + mean).view_as(x).clamp(-1, 1)


def score_ends(rebuilt: Tensor, x: Tensor) -> dict[str, float]:
    """How well photos (N, 3, S, S) in [-1, 1] survive as `rebuilt`."""
    return {"psnr": float(psnr((rebuilt + 1) / 2, (x + 1) / 2)), "ssim": ssim((rebuilt + 1) / 2, (x + 1) / 2).item(),
            "sharpness": (edge_strength(rebuilt) / edge_strength(x)).mean().item()}


@torch.inference_mode()
def score_middles(net: BetaVAE, look: Look, x_a: Tensor, x_b: Tensor, others: Tensor) -> dict[str, dict[str, float]]:
    """The scores of the module's docstring for every path and for both cross-fades.

    x_a, x_b: (N, 3, S, S), the pairs to morph. others: (M, 3, S, S), photos of both domains that are in no pair; their
    reconstructions are what the middles should look like. The row "ends" is the floor: the reconstructions of the
    pairs themselves.
    """
    z_a, z_b = (in_batches(lambda b: net.encode(b)[0], x) for x in (x_a, x_b))
    end_a, end_b = in_batches(net.decode, z_a), in_batches(net.decode, z_b)
    edges = (edge_strength(end_a) + edge_strength(end_b)) / 2
    target = look(rebuild(net, others))
    origin = net.decode(torch.zeros_like(z_a[:1])).expand_as(end_a)

    def faded(alpha: float) -> Tensor:
        arc = slerp(*((end - origin).flatten(1) for end in (end_a, end_b)), torch.tensor(alpha))
        return arc.view_as(origin) + origin

    ways = {name: (lambda alpha, path=path: in_batches(net.decode, path(z_a, z_b, torch.tensor(alpha))))
            for name, path in PATHS.items()}
    ways |= {"cross-fade": lambda alpha: torch.lerp(end_a, end_b, alpha), "cross-fade, full contrast": faded}

    look_a, look_b = look(end_a), look(end_b)
    unit = kernel_distance(look_a, look_b)
    out = {"ends": {"strangeness": kernel_distance(torch.cat([look_a, look_b]), target) / unit}}
    for name, way in ways.items():
        middle = way(0.5)
        out[name] = {"novelty": novelty(middle, [end_a, end_b, origin]).mean().item(),
                     "strangeness": kernel_distance(look(middle), target) / unit,
                     "sharpness": (edge_strength(middle) / edges).mean().item(),
                     "jump": largest_jump(torch.stack([way(i / STEPS) for i in range(STEPS + 1)])).mean().item()}
    return out


@torch.inference_mode()
def describe_codes(net: BetaVAE, x: Tensor) -> dict[str, float]:
    """What the codes hold and where they lie: the KL divergence in nats, the typical length of a mean code and of a
    sampled one, next to sqrt(d), the radius of the shell that a standard Gaussian fills, and the mean cosine between
    the codes of two different photos."""
    codes = [net.encode(x[i:i + BATCH]) for i in range(0, len(x), BATCH)]
    mu, logvar = (torch.cat(part) for part in zip(*codes))
    unit = mu / mu.norm(dim=1, keepdim=True)
    n = len(unit)
    cosine = ((unit @ unit.T).sum() - n) / (n * (n - 1))
    return {"kl": kl_per_dimension(mu, logvar).sum().item(), "mean_length": mu.norm(dim=1).mean().item(),
            "sampled_length": (mu.square() + logvar.exp()).sum(1).sqrt().mean().item(),
            "shell": mu.shape[1] ** 0.5, "cosine": cosine.item()}
