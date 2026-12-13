"""Mixture transport: match the clip's entities to the painting's, and give each clip entity its own map.

Both sides are Gaussian mixtures whose components are entities: N(mu_k, S_k) with weight a_k (its
share of the clip's cells) on the clip side, N(mu_l, S_l) with weight b_l on the painting side.

* Cost of sending clip entity k to painting entity l: the squared W2 distance between their
  Gaussians, optionally mixed with the distance between where they sit in the frame.
* Coupling pi: the cheapest plan whose rows sum to a and whose columns sum to b (a small linear
  program, k x k_s unknowns). The column constraint stops every entity from picking the same
  painting region. That is the mixture distance MW2 (Delon and Desolneux 2020). With `unbalanced`
  > 0 a column may stay up to that share empty, so small painting details can go unused.
* Map of clip entity k: the average of its pairwise Gaussian maps, weighted by its row of pi:
  T_k(z) = sum_l w_kl (mu_l + A_kl (z - mu_k)), w_kl = pi_kl / a_k. It is affine, so it is one
  GaussianOT(mu_c = mu_k, mu_s = T_k(mu_k), A = sum_l w_kl A_kl) and moves along the alpha path
  (with the optional noise-gain cap) exactly as v0.1's single map does.

Covariances: entity estimates are shrunk toward the whole side's, (n S_k + tau S) / (n + tau), so
small entities stay full rank (Ledoit-Wolf style). The maps then use (1 - lambda) S_k + lambda S
(cov_blend): lambda = 1 gives every entity the whole side's covariance, so every A_kl is v0.1's A
and the maps differ only in where they send each entity's mean (means-only transport, v0.2a);
lambda = 0 gives full per-entity maps. With one entity per side all of this is v0.1's map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from stwm_utils.transfer import GaussianOT, StreamingGaussian, ot_from_stats, w2_gaussian


@dataclass
class Side:
    """The entities of one side: count (cells), mean, covariance and centroid (y, x in [0, 1]) of each, and the
    whole side's mean and covariance (float64 tensors)."""
    n: np.ndarray            # (K,)
    mu: torch.Tensor         # (K, C)
    cov: torch.Tensor        # (K, C, C)
    centroid: np.ndarray     # (K, 2)
    mu_all: torch.Tensor     # (C,)
    cov_all: torch.Tensor    # (C, C)

    @property
    def k(self) -> int:
        return len(self.n)

    @property
    def share(self) -> np.ndarray:
        return self.n / self.n.sum()


class SideStats:
    """Accumulates per-entity statistics from latent frames and their hard labels."""

    def __init__(self, c: int):
        self.c = c
        self.acc: dict[int, StreamingGaussian] = {}
        self.pos: dict[int, np.ndarray] = {}

    def add(self, z: torch.Tensor, labels: np.ndarray) -> None:
        """z: (C, h, w) one frame's latents; labels: (h, w) entity ids (any non-negative ints)."""
        c, h, w = z.shape
        flat = z.reshape(c, -1).T
        lab = labels.ravel()
        yy, xx = np.mgrid[0:h, 0:w]
        pos = np.stack([(yy.ravel() + 0.5) / h, (xx.ravel() + 0.5) / w], 1)
        for e in np.unique(lab):
            sel = lab == e
            g = self.acc.setdefault(int(e), StreamingGaussian(c))
            g.add(flat[torch.from_numpy(sel)].T.reshape(c, -1, 1))
            p = self.pos.setdefault(int(e), np.zeros(2))
            p += pos[sel].sum(0)

    def ids(self) -> list[int]:
        return sorted(self.acc)

    def result(self, mu_all: torch.Tensor, cov_all: torch.Tensor, tau: float) -> Side:
        """Per-entity Gaussians (ids in ascending order), shrunk toward (mu_all, cov_all) with weight n / (n + tau)."""
        ids = self.ids()
        n = np.array([self.acc[e].n for e in ids], np.float64)
        mus, covs = [], []
        for e, ne in zip(ids, n):
            mu, S = self.acc[e].result() if ne > 1 else (self.acc[e].s1 / max(ne, 1), torch.zeros_like(cov_all))
            covs.append((ne * S + tau * cov_all) / (ne + tau) if tau > 0 else S)
            mus.append(mu)
        cent = np.stack([self.pos[e] / max(self.acc[e].n, 1) for e in ids])
        return Side(n=n, mu=torch.stack(mus), cov=torch.stack(covs), centroid=cent, mu_all=mu_all, cov_all=cov_all)


def coupling(cost: np.ndarray, a: np.ndarray, b: np.ndarray, unbalanced: float = 0.0) -> np.ndarray:
    """The cheapest plan pi >= 0 with rows summing to a and columns to b (columns at most b / (1 - unbalanced)
    when unbalanced > 0, so a column may stay that share empty). a and b each sum to 1."""
    from scipy.optimize import linprog

    k, ks = cost.shape
    rows = np.zeros((k, k * ks))
    for i in range(k):
        rows[i, i * ks:(i + 1) * ks] = 1
    cols = np.zeros((ks, k * ks))
    for j in range(ks):
        cols[j, j::ks] = 1
    if unbalanced > 0:
        res = linprog(cost.ravel(), A_ub=cols, b_ub=b / (1 - min(unbalanced, 0.99)), A_eq=rows, b_eq=a,
                      bounds=(0, None), method="highs")
    else:
        res = linprog(cost.ravel(), A_eq=np.vstack([rows, cols]), b_eq=np.concatenate([a, b]), bounds=(0, None),
                      method="highs")
    if res.status != 0:
        raise RuntimeError(f"entity matching failed: {res.message}")
    return np.clip(res.x.reshape(k, ks), 0, None)


@dataclass
class Transport:
    """The fitted transport: one map per clip entity, and what it came from."""
    maps: list[GaussianOT]      # one per clip entity, in Side order
    pi: np.ndarray              # (K, Ks) coupling, rows sum to the clip entities' shares
    cost: np.ndarray            # (K, Ks) the matching cost
    shared_A: bool              # every map has the same linear part (means-only transport)
    w2_all: float               # W2 between the whole clip and the whole painting (v0.1's distance)

    def weights(self) -> np.ndarray:
        """(K, Ks) each clip entity's row of the coupling, normalised to sum to 1."""
        return self.pi / np.maximum(self.pi.sum(1, keepdims=True), 1e-12)


def fit_transport(content: Side, style: Side, eps: float = 1e-3, cov_blend: float = 1.0,
                  position_weight: float = 0.0, unbalanced: float = 0.0) -> Transport:
    """Match clip entities to painting entities (MW2 coupling) and build each clip entity's affine map."""
    root = ot_from_stats(content.mu_all, content.cov_all, style.mu_all, style.cov_all, eps)
    K, Ks = content.k, style.k
    eye = torch.eye(content.cov_all.shape[0], dtype=torch.float64)
    # matching cost: W2^2 between the entities' own (shrunk) Gaussians
    w2sq = np.array([[w2_gaussian(content.mu[i], content.cov[i] + eps * eye, style.mu[j], style.cov[j] + eps * eye) ** 2
                      for j in range(Ks)] for i in range(K)])
    cost = w2sq / max(float(w2sq.mean()), 1e-12)
    if position_weight > 0:
        pos = ((content.centroid[:, None] - style.centroid[None]) ** 2).sum(-1)
        cost = (1 - position_weight) * cost + position_weight * pos / max(float(pos.mean()), 1e-12)
    pi = coupling(cost, content.share, style.share, unbalanced)
    w = pi / np.maximum(pi.sum(1, keepdims=True), 1e-12)

    lam = float(np.clip(cov_blend, 0.0, 1.0))
    shared = lam == 1.0
    if shared:  # every pair has the whole sides' covariances: every A_kl is v0.1's A
        A_pairs = None
    else:
        S_c = [(1 - lam) * content.cov[i] + lam * content.cov_all for i in range(K)]
        S_s = [(1 - lam) * style.cov[j] + lam * style.cov_all for j in range(Ks)]
    maps = []
    for i in range(K):
        nu = sum(float(w[i, j]) * style.mu[j] for j in range(Ks))
        if shared:
            A = root.A
        else:
            A = torch.zeros_like(root.A)
            for j in range(Ks):
                if w[i, j] > 1e-9:
                    A = A + float(w[i, j]) * ot_from_stats(content.mu[i], S_c[i], style.mu[j], S_s[j], eps).A
        maps.append(GaussianOT(mu_c=content.mu[i], mu_s=nu, A=A, w2=float(np.sqrt((w[i] * w2sq[i]).sum()))))
    return Transport(maps=maps, pi=pi, cost=cost, shared_A=shared, w2_all=root.w2)


def single_map(content_mu: torch.Tensor, content_cov: torch.Tensor, style_mu: torch.Tensor, style_cov: torch.Tensor,
               eps: float = 1e-3) -> Transport:
    """One entity on each side: v0.1's clip-level map, as a Transport."""
    ot = ot_from_stats(content_mu, content_cov, style_mu, style_cov, eps)
    return Transport(maps=[ot], pi=np.ones((1, 1)), cost=np.zeros((1, 1)), shared_A=True, w2_all=ot.w2)


@torch.no_grad()
def move(z: torch.Tensor, mem: torch.Tensor, tr: Transport, alpha: float, max_gain: float | None = None) -> torch.Tensor:
    """Latents z (T, C, h, w) and memberships mem (T, K, h, w) -> sum_k mem_k * (z moved by entity k's map).

    With one map this is exactly v0.1's GaussianOT.apply. When every map shares its linear part P (means-only
    transport) the sum is P z plus a per-cell shift, one matrix product instead of K."""
    if len(tr.maps) == 1:
        return tr.maps[0].apply(z, alpha, max_gain)
    if alpha == 0:
        return z
    c = z.shape[1]
    flat = z.movedim(1, -1).reshape(-1, c).double()
    W = mem.movedim(1, -1).reshape(-1, mem.shape[1]).double()
    if tr.shared_A:
        P = tr.maps[0].path_matrix(alpha, max_gain)
        shift = torch.stack([ot.mu_c + alpha * (ot.mu_s - ot.mu_c) - P @ ot.mu_c for ot in tr.maps])  # (K, C)
        out = flat @ P.T + W @ shift
    else:
        out = torch.zeros_like(flat)
        for k, ot in enumerate(tr.maps):
            P = ot.path_matrix(alpha, max_gain)
            out += W[:, k:k + 1] * (ot.mu_c + alpha * (ot.mu_s - ot.mu_c) + (flat - ot.mu_c) @ P.T)
    return out.to(z.dtype).reshape(z.shape[0], z.shape[2], z.shape[3], c).movedim(-1, 1)


def gains(tr: Transport, alpha: float) -> list[float]:
    """Noise gain of each entity's path at alpha: the largest singular value of (1 - alpha) I + alpha A_k."""
    if tr.shared_A:
        return [tr.maps[0].gain(alpha)] * len(tr.maps)
    return [ot.gain(alpha) for ot in tr.maps]
