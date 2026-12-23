"""The training losses, as named terms so that each one can be followed on its own in MLflow.

Supervised terms teach the four heads. Consistency terms compare two differently styled views of the
same scenes: the content is the same, so whatever differs between the two outputs is style.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import OFFSET_SCALE_PX


def dice_ce(logits: torch.Tensor, sem: torch.Tensor) -> torch.Tensor:
    """Cross-entropy plus the soft Dice loss of the classes other than background."""
    n_classes = logits.shape[1]
    cross_entropy = F.cross_entropy(logits, sem)
    p = logits.softmax(1)
    truth = F.one_hot(sem, n_classes).permute(0, 3, 1, 2).float()
    overlap = (p * truth).sum((0, 2, 3))
    total = p.sum((0, 2, 3)) + truth.sum((0, 2, 3))
    dice = 1 - ((2 * overlap + 1) / (total + 1))[1:].mean()
    return cross_entropy + dice


def sdm_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 plus a penalty on the wrong sign, that is, the wrong side of the outline."""
    return F.l1_loss(pred, target) + (-(pred * target)).clamp_min(0).mean()


def heat_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared error, 10 times heavier at a centre than far from one: centres are few pixels."""
    return 10 * ((pred - target) ** 2 * (1 + 9 * target)).mean()


def offset_loss(pred: torch.Tensor, target: torch.Tensor, on_object: torch.Tensor) -> torch.Tensor:
    """Mean absolute error over object pixels (on_object, (B, H, W) bool), in units of OFFSET_SCALE_PX."""
    m = on_object.unsqueeze(1).float()
    return ((pred - target).abs() * m).sum() / (2 * m.sum() + 1) / OFFSET_SCALE_PX


def js_divergence(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence between two class maps: symmetric, and at most log 2 per pixel."""
    pa, pb = logits_a.softmax(1), logits_b.softmax(1)
    middle = 0.5 * (pa + pb)

    def kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return (p * (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum(1).mean()

    return 0.5 * kl(pa, middle) + 0.5 * kl(pb, middle)


def feature_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """1 - cosine similarity of two feature maps, averaged over positions."""
    a, b = (F.normalize(f.flatten(2), dim=1) for f in (a, b))
    return (1 - (a * b).sum(1)).mean()


def whitening_loss(a: torch.Tensor, b: torch.Tensor, top_ratio: float = 0.3) -> torch.Tensor:
    """Instance-selective whitening (RobustNet, Choi et al., 2021), for two views of the same scenes.

    The channel covariances that change most between the two styles (the top_ratio of them) carry style:
    push those to 0, and leave the others alone.
    """
    def covariance(f: torch.Tensor) -> torch.Tensor:
        b, c, h, w = f.shape
        f = f.flatten(2)
        f = (f - f.mean(-1, keepdim=True)) / (f.std(-1, keepdim=True) + 1e-5)
        return f @ f.transpose(1, 2) / (h * w)

    cov_a, cov_b = covariance(a), covariance(b)
    c = cov_a.shape[1]
    upper = torch.triu(torch.ones(c, c, dtype=torch.bool), diagonal=1)
    with torch.no_grad():
        change = ((cov_a - cov_b) ** 2).mean(0)[upper]
        weakest_kept = change.topk(max(1, int(top_ratio * change.numel()))).values.min()
        style = torch.zeros(c, c, dtype=torch.bool)
        style[upper] = change >= weakest_kept
    return 0.5 * (cov_a[:, style].abs().mean() + cov_b[:, style].abs().mean())


def supervised_terms(out: dict[str, torch.Tensor], sem: torch.Tensor,
                     targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> dict[str, torch.Tensor]:
    """One term per head. targets: heat, off and sdm from instances.instance_targets."""
    heat, off, sdm = targets
    return {"class": dice_ce(out["logits"], sem), "distance": sdm_loss(out["sdm"], sdm),
            "centre": heat_loss(out["heat"], heat), "offset": offset_loss(out["off"], off, sem > 0)}


def consistency_terms(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What differs between the outputs for two views, unweighted; b already back in a's frame."""
    return {"js": js_divergence(a["logits"], b["logits"]), "centre": ((a["heat"] - b["heat"]) ** 2).mean(),
            "offset": (a["off"] - b["off"]).abs().mean(),
            "feature": feature_distance(a["bottleneck"], b["bottleneck"]),
            "whitening": whitening_loss(a["shallow"], b["shallow"])}
