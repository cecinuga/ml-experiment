"""Mixture transport: one entity per side is v0.1's map; means-only maps share v0.1's A; the coupling's rules."""

import numpy as np
import pytest
import torch

from stwm.mixture import Side, SideStats, coupling, fit_transport, gains, move, single_map
from stwm_utils.transfer import StreamingGaussian, ot_from_stats


def side_from(z: torch.Tensor, labels: np.ndarray, tau: float = 0.0) -> Side:
    acc = StreamingGaussian(z.shape[1])
    acc.add(z)
    ss = SideStats(z.shape[1])
    for t in range(len(z)):
        ss.add(z[t], labels[t])
    return ss.result(*acc.result(), tau)


def two_region_latents(seed=0, c=6, t=2, h=8, w=10, shift=2.0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(t, c, h, w, generator=g)
    z[:, :, :, w // 2:] += shift
    lab = np.zeros((t, h, w), int)
    lab[:, :, w // 2:] = 1
    return z, lab


def test_one_entity_per_side_is_v01s_map():
    zc, _ = two_region_latents(0)
    zs, _ = two_region_latents(1, shift=-1.0)
    zs = zs * 1.7
    c = side_from(zc, np.zeros((2, 8, 10), int))
    s = side_from(zs, np.zeros((2, 8, 10), int))
    tr = fit_transport(c, s)
    ref = ot_from_stats(c.mu_all, c.cov_all, s.mu_all, s.cov_all)
    assert torch.allclose(tr.maps[0].A, ref.A) and torch.allclose(tr.maps[0].mu_s, ref.mu_s, atol=1e-9)
    one = single_map(c.mu_all, c.cov_all, s.mu_all, s.cov_all)
    mem = torch.ones(2, 1, 8, 10)
    assert torch.equal(move(zc, mem, one, 0.6), ref.apply(zc, 0.6))


def test_means_only_shares_the_clip_map_and_sends_means_to_their_match():
    zc, lc = two_region_latents(0, shift=3.0)
    zs, ls = two_region_latents(1, shift=-3.0)            # the painting's right half is the dark one
    tr = fit_transport(side_from(zc, lc, 16), side_from(zs, ls, 16), cov_blend=1.0)
    assert tr.shared_A and torch.equal(tr.maps[0].A, tr.maps[1].A)
    # order is kept: the clip's bright half (right) gets the painting's bright half (left), and the other way round
    assert tr.pi[1, 0] > 0.49 and tr.pi[0, 1] > 0.49
    assert np.allclose(tr.pi.sum(1), [0.5, 0.5]) and np.allclose(tr.pi.sum(0), [0.5, 0.5])
    # the fast path (one matrix product plus a shift per cell) equals the general one
    mem = torch.rand(2, 2, 8, 10)
    mem = mem / mem.sum(1, keepdim=True)
    fast = move(zc, mem, tr, 0.6, max_gain=1.2)
    tr.shared_A = False
    assert torch.allclose(fast, move(zc, mem, tr, 0.6, max_gain=1.2), atol=1e-5)


def test_full_maps_and_gain_cap():
    zc, lc = two_region_latents(0)
    zs, ls = two_region_latents(1)
    zs[:, :, :, :5] *= 4.0                                   # a wide painting region: full maps must stretch
    c, s = side_from(zc, lc, 16), side_from(zs, ls, 16)
    full = fit_transport(c, s, cov_blend=0.0)
    means = fit_transport(c, s, cov_blend=1.0)
    assert not full.shared_A and max(gains(full, 0.8)) > max(gains(means, 0.8))
    assert max(ot.gain(0.8) for ot in full.maps) > 1.5
    assert all(float(torch.linalg.matrix_norm(ot.path_matrix(0.8, 1.5), ord=2)) <= 1.5 + 1e-9 for ot in full.maps)


def test_coupling_marginals_unbalanced_and_position():
    cost = np.array([[0.0, 1.0, 5.0], [0.2, 0.0, 5.0]])
    a, b = np.array([0.5, 0.5]), np.array([0.4, 0.4, 0.2])
    pi = coupling(cost, a, b)
    assert np.allclose(pi.sum(1), a, atol=1e-9) and np.allclose(pi.sum(0), b, atol=1e-9)
    loose = coupling(cost, a, b, unbalanced=0.5)              # the expensive third region may go unused
    assert np.allclose(loose.sum(1), a, atol=1e-9) and loose[:, 2].sum() < 1e-9
    # two look-alike entities: position decides which painting entity each one gets
    z = torch.zeros(1, 3, 4, 6)
    lab = np.zeros((1, 4, 6), int)
    lab[0, 2:] = 1                                           # entity 1 at the bottom
    c = side_from(z + 0.01 * torch.randn(1, 3, 4, 6), lab, 4)
    s = side_from(z + 0.01 * torch.randn(1, 3, 4, 6), 1 - lab, 4)   # painting entity 0 at the bottom
    tr = fit_transport(c, s, position_weight=1.0)
    assert tr.pi[1, 0] > 0.49 and tr.pi[0, 1] > 0.49
