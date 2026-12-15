"""The zero-weight parts of semantic STWM v1.0: world code, shift, per-entity low-pass, projection, shape slack.

Every function works on standardised latents (B, C, h, w) and on entities given as soft masks
(B, K, h, w) that sum to 1 over K at every cell (an unused entity is all zeros).

    world code      w = [mean, log std] of each latent channel: 2C numbers, orderless, no layout
    shift           z~ = std_w (z - mean_z) / std_z + mean_w   (AdaIN, the diagonal case of v0.1's map)
    low-pass        L z = sum_k m_k (g_k * (m_k z)) / (g_k * m_k)  (normalised convolution in each entity)
    projection      z' = s + g - L g  on fixed cells; z' = s + g in the slack band around outlines, where G may
                    change every scale, the outline included

Why the shift comes first: L keeps every entity's local mean (it is a weighted local average), and
I - L has zero response at frequency 0, so the generator cannot change an entity's mean at all.
Means are half of the world code. Moving them first, in closed form, leaves the generator the part
it can do: the structure finer than the cutoff.

Why normalised convolution: a plain blur mixes the background into the object near its outline
and the outline melts; dividing by the blurred mask averages only over cells of the same entity,
so the outline stays where the mask puts it (probe 2 in the design doc: silhouette IoU 0.93 to 0.98).

What "exact" means: away from the slack band, z' - s = (I - L) g has no component at frequency 0
and a response 1 - exp(-sigma^2 w^2 / 2) below the cutoff: scales well above sigma come only from
the source. Near the cutoff the generator can still move the kept band by up to a quarter of
what it writes there (L - L^2 peaks at 1/4).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- world code


def world_code(z: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-4) -> torch.Tensor:
    """(B, C, h, w) latents -> (B, 2C) codes [mean, log std] per channel over every cell, or weighted by
    `weight` (B, 1, h, w) (e.g. one entity's mask)."""
    if weight is None:
        mean = z.mean((2, 3))
        var = z.var((2, 3), unbiased=False)
    else:
        wsum = weight.sum((2, 3)).clamp_min(eps)
        mean = (z * weight).sum((2, 3)) / wsum
        var = ((z - mean[..., None, None]) ** 2 * weight).sum((2, 3)) / wsum
    return torch.cat([mean, 0.5 * torch.log(var + eps)], 1)


def split_code(code: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 2C) -> mean (B, C), std (B, C)."""
    c = code.shape[1] // 2
    return code[:, :c], code[:, c:].exp()


def shift(z: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Move every channel of z from the statistics of code `src` to those of code `dst` (AdaIN)."""
    ms, ss = split_code(src)
    md, sd = split_code(dst)
    return (z - ms[..., None, None]) / ss[..., None, None] * sd[..., None, None] + md[..., None, None]


# ---------------------------------------------------------------------------------------------- low-pass


def _gauss_bank(sigmas: torch.Tensor, radius: int) -> torch.Tensor:
    """(N,) sigmas in cells -> (N, 2 radius + 1) normalised 1-D Gaussians (sigma <= 0: a delta)."""
    x = torch.arange(-radius, radius + 1, device=sigmas.device, dtype=torch.float32)
    s = sigmas.float().clamp_min(1e-3)[:, None]
    k = torch.exp(-0.5 * (x[None] / s) ** 2)
    k = torch.where(sigmas[:, None] > 0, k, (x[None] == 0).float())
    return k / k.sum(1, keepdim=True)


def blur(x: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Separable Gaussian blur with zero padding, a different sigma for each map: x (N, M, h, w), sigmas (N,)
    (one sigma for all M channels of item n). Zero padding is what normalised convolution needs: outside the
    frame there is no entity, so a cell near the edge averages only over cells inside it."""
    n, m, h, w = x.shape
    radius = int(min(math.ceil(3 * float(sigmas.max())), max(h, w)))
    if radius == 0:
        return x
    k = _gauss_bank(sigmas, radius).repeat_interleave(m, 0)  # (n m, 2r + 1)
    flat = x.reshape(1, n * m, h, w)
    flat = F.conv2d(flat, k[:, None, None, :], padding=(0, radius), groups=n * m)
    flat = F.conv2d(flat, k[:, None, :, None], padding=(radius, 0), groups=n * m)
    return flat.reshape(n, m, h, w)


def lowpass(z: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Per-entity normalised convolution: sum_k m_k (g_k * (m_k z)) / (g_k * m_k).

    z (B, C, h, w); masks (B, K, h, w); sigmas (B, K) in cells. Each entity is blurred only with
    itself, so no other entity leaks in and the entity's local means are kept. Each ratio is a weighted average
    of z, so it stays bounded even where the blurred mask is tiny; where it is 0 the numerator is 0 too.
    """
    b, c, h, w = z.shape
    k = masks.shape[1]
    num = (masks[:, :, None] * z[:, None]).reshape(b * k, c, h, w)
    num = blur(num, sigmas.reshape(-1))
    den = blur(masks.reshape(b * k, 1, h, w), sigmas.reshape(-1))
    per = (num / den.clamp_min(1e-12)).reshape(b, k, c, h, w)
    return (masks[:, :, None] * per).sum(1)


# ---------------------------------------------------------------------------------------------- outlines


def outline(masks: torch.Tensor) -> torch.Tensor:
    """(B, 1, h, w) how much each cell sits on an outline between entities, in [0, 1]: half the summed absolute
    difference of the masks to the 4 neighbours, largest neighbour taken. Hard masks give 1 on both sides of an
    outline and 0 elsewhere; soft masks give a soft ridge. A continuous function of the masks, with no argmax,
    so memberships that move a little between frames move the outline map a little (no flicker)."""
    m = F.pad(masks, (1, 1, 1, 1), mode="replicate")
    c = m[..., 1:-1, 1:-1]
    diffs = [(c - m[..., 1:-1, :-2]), (c - m[..., 1:-1, 2:]), (c - m[..., :-2, 1:-1]), (c - m[..., 2:, 1:-1])]
    return torch.stack([0.5 * d.abs().sum(1, keepdim=True) for d in diffs]).amax(0).clamp(0, 1)


def fixed_map(masks: torch.Tensor, slack: torch.Tensor | int) -> torch.Tensor:
    """(B, 1, h, w): 1 where the shape is kept exactly, 0 in a band of `slack` cells (per item, (B,) or one int)
    around every outline, where the generator may move the outline (soft at soft outlines). slack 0: all ones."""
    b = masks.shape[0]
    slack = torch.as_tensor(slack, device=masks.device).reshape(-1).expand(b).long()
    if int(slack.max()) <= 0:
        return torch.ones_like(masks[:, :1])
    edge = outline(masks)
    band = torch.zeros_like(edge)
    for r in torch.unique(slack).tolist():
        if r <= 0:
            continue
        sel = slack == r
        band[sel] = F.max_pool2d(edge[sel], 2 * r + 1, stride=1, padding=r)  # a max is continuous: no threshold
    return 1 - band


def cutoff_map(masks: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """(B, 1, h, w) log cutoff at each cell (mask-weighted), one of the generator's inputs."""
    return (masks * torch.log(sigmas.clamp_min(1e-3))[..., None, None]).sum(1, keepdim=True)


def guide(masks: torch.Tensor, sigmas: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
    """The generator's extra input maps (B, 3, h, w): log cutoff, entity outlines, where the shape is fixed."""
    return torch.cat([cutoff_map(masks, sigmas), outline(masks), fixed], 1)


GUIDE_CHANNELS = 3


# ---------------------------------------------------------------------------------------------- projection


def project(s: torch.Tensor, g: torch.Tensor, masks: torch.Tensor, sigmas: torch.Tensor,
            fixed: torch.Tensor) -> torch.Tensor:
    """The generator's output g (B, C, h, w) -> the final latent z' = s + g - fixed * L g. On fixed cells only g's
    detail finer than each entity's cutoff is added to the kept bands s; in the slack band (fixed = 0) all of g is
    added, so G may move the outline there. g = 0 (the generator at initialisation) gives z' = s everywhere."""
    return s + g - fixed * lowpass(g, masks, sigmas)


# ---------------------------------------------------------------------------------------------- training entities


def random_entities(b: int, k_max: int, h: int, w: int, smooth: float, temperature: float,
                    cutoff: tuple[float, float], gen: torch.Generator | None = None,
                    device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Random soft partitions for training: (masks (b, k_max, h, w), sigmas (b, k_max)).

    Each item gets 1 to k_max entities: smooth random fields (Gaussian blur of white noise, `smooth`
    cells), standardised, then a softmax at `temperature` (small = nearly hard edges). Unused
    entities are all zeros. Each entity draws its cutoff log-uniformly in [cutoff[0], cutoff[1]] cells.
    No objects and no labels: the generator must learn the projection for any shape.
    """
    noise = torch.randn(b, k_max, h, w, generator=gen).to(device)
    if smooth > 0:
        noise = blur(noise.reshape(b * k_max, 1, h, w), torch.full((b * k_max,), float(smooth), device=device))
        noise = noise.reshape(b, k_max, h, w)
    noise = (noise - noise.mean((2, 3), keepdim=True)) / noise.std((2, 3), keepdim=True).clamp_min(1e-6)
    k = torch.randint(1, k_max + 1, (b,), generator=gen).to(device)
    used = torch.arange(k_max, device=device)[None] < k[:, None]
    logits = torch.where(used[..., None, None], noise / max(temperature, 1e-3), torch.full_like(noise, -1e9))
    masks = logits.softmax(1)
    lo, hi = math.log(cutoff[0]), math.log(cutoff[1])
    sigmas = torch.exp(lo + (hi - lo) * torch.rand(b, k_max, generator=gen)).to(device)
    return masks, sigmas


# ---------------------------------------------------------------------------------------------- motion


def warp(x: torch.Tensor, back: torch.Tensor) -> torch.Tensor:
    """Sample x (B, M, h, w) where each cell of the next frame comes from: back (B, 2, h, w) = (dy, dx) in cells
    from the next frame to this one (bilinear, edges replicated)."""
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    y = (yy[None] + back[:, 0]) / max(h - 1, 1) * 2 - 1
    xg = (xx[None] + back[:, 1]) / max(w - 1, 1) * 2 - 1
    grid = torch.stack([xg, y], -1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)
