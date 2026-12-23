"""Objects to per-pixel maps (the training targets), and the network's maps back to objects.

Bottom-up instance segmentation: every pixel votes for the position of its own object's centre
(pixel + offset), and joins the detected centre nearest to its vote. The targets are pure functions of
geometry, so they are the same in every domain. Nothing here is learned.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

UNKNOWN = -1                # class of an object that was found but fits none of the known classes
CENTRE_SIGMA_PX = 2.0       # width of the Gaussian drawn on each centre
SDM_CLIP_PX = 8.0           # signed distances saturate here, then are scaled to -1 to 1
VOTE_CHUNK = 65_536         # votes matched at once: 1M pixels x 300 centres in one go would need over 1 GB

Instances = tuple[np.ndarray, dict[int, int]]       # (H, W) map of ids 1..K, 0 = background; id -> class


def instance_targets(inst: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """inst: (B, H, W) ints, 0 = background, k > 0 = object id.

    Returns float32 maps: heat (B, 1, H, W), a Gaussian on each object's centre of mass; off (B, 2, H, W),
    (dy, dx) in px from each object pixel to that centre; sdm (B, 1, H, W), the distance to the pixel's own
    object outline over SDM_CLIP_PX, clipped to -1 to 1, negative inside.
    """
    b, h, w = inst.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    heat = np.zeros((b, 1, h, w), np.float32)
    off = np.zeros((b, 2, h, w), np.float32)
    sdm = np.zeros((b, 1, h, w), np.float32)
    for i in range(b):
        background = inst[i] == 0
        if background.any():
            sdm[i, 0][background] = distance_transform_edt(background)[background]
        for k in np.unique(inst[i][~background]):
            m = inst[i] == k
            cy, cx = yy[m].mean(), xx[m].mean()
            bump = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * CENTRE_SIGMA_PX ** 2))
            heat[i, 0] = np.maximum(heat[i, 0], bump)
            off[i, 0][m] = cy - yy[m]
            off[i, 1][m] = cx - xx[m]
            sdm[i, 0][m] = -distance_transform_edt(m)[m]
    return torch.from_numpy(heat), torch.from_numpy(off), torch.from_numpy(np.clip(sdm / SDM_CLIP_PX, -1, 1))


def unflip(out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The network's output on a mirrored image, back in the original frame: mirror the maps, negate dx."""
    back = {k: v.flip(-1) for k, v in out.items()}
    back["off"] = torch.cat([back["off"][:, :1], -back["off"][:, 1:]], 1)
    return back


@torch.no_grad()
def group_instances(out: dict[str, torch.Tensor], threshold: float = 0.25, unknown_conf: float = 0.5,
                    unknown_class: int | None = None, nms_px: int = 5, top_k: int = 300,
                    min_px: int = 8) -> list[Instances]:
    """The network's output maps (SFInstUNet.forward) to one (instance map, classes) per image.

    A centre is a local maximum of the heatmap over nms_px that exceeds `threshold`; the top_k strongest
    are kept. An object's mask comes from the class head if that head calls at least half of it an
    object, else from the distance map (sdm < 0), so an object the class head misses is still cut out.
    Objects under min_px pixels are dropped.

    unknown_conf: an object gets a class only if that class's mean probability over the object reaches
    this value, else UNKNOWN. 0 = always name it.
    unknown_class: the semantic class trained as "no known class" (augment.paste_unknown), named UNKNOWN too.
    """
    prob = out["logits"].softmax(1)
    named = prob.argmax(1) > 0
    foreground = named | (out["sdm"][:, 0] < 0)
    heat, off = out["heat"][:, 0], out["off"]
    _, h, w = heat.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=heat.device), torch.arange(w, device=heat.device), indexing="ij")
    is_peak = (heat == F.max_pool2d(heat[:, None], nms_px, 1, nms_px // 2)[:, 0]) & (heat > threshold)
    results = []
    for i in range(len(heat)):
        inst = torch.zeros(h, w, dtype=torch.long, device=heat.device)
        classes: dict[int, int] = {}
        peaks = is_peak[i].nonzero()
        if len(peaks) > top_k:
            peaks = peaks[heat[i][peaks[:, 0], peaks[:, 1]].topk(top_k).indices]
        m = foreground[i]
        if len(peaks) and m.any():
            votes = torch.stack([yy[m] + off[i, 0][m], xx[m] + off[i, 1][m]], 1)
            owner = torch.cat([torch.cdist(v, peaks.float()).argmin(1) for v in votes.split(VOTE_CHUNK)])
            size = torch.bincount(owner, minlength=len(peaks))
            size_named = torch.bincount(owner[named[i][m]], minlength=len(peaks))
            seen = size_named >= 0.5 * size                     # the class head sees it: its mask is the sharper one
            kept = named[i][m] | ~seen[owner]
            m = m.clone()
            m[foreground[i]] = kept
            owner, size = owner[kept], torch.where(seen, size_named, size)
            p = torch.zeros(len(peaks), prob.shape[1] - 1, device=heat.device)
            p.index_add_(0, owner, prob[i][1:][:, m].T)
            confidence, best = (p / size.clamp_min(1)[:, None]).max(1)
            large = size >= min_px
            new_id = torch.where(large, large.cumsum(0), 0)
            inst[m] = new_id[owner]
            for j in large.nonzero()[:, 0].tolist():
                c = int(best[j]) + 1
                known = confidence[j] >= unknown_conf and c != unknown_class
                classes[int(new_id[j])] = c if known else UNKNOWN
        results.append((inst.cpu().numpy(), classes))
    return results
