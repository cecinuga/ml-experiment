"""The entity tree: the two-stage Ward tree equals scikit-learn's, the cuts, the boundary term, windows and links."""

import numpy as np
import pytest
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering

from stwm.tree import (auto_k, border_cells, build_tree, cut, grid_edges, link, pad_border, stability, window_edges,
                       windows)


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two label arrays split the items the same way (whatever the label numbers)."""
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def test_grid_and_window_edges():
    assert len(grid_edges(3, 4)) == 3 * 3 + 2 * 4
    disp = [np.zeros((3, 4, 2), np.float32)] * 2
    e = window_edges(3, 3, 4, disp)
    assert len(e) == 3 * 17 + 2 * 12 and e.max() == 3 * 12 - 1
    # zero flow links every cell to itself in the next frame
    assert np.array_equal(e[3 * 17:3 * 17 + 12, 1] - e[3 * 17:3 * 17 + 12, 0], np.full(12, 12))


@pytest.mark.parametrize("fine", [30, 60, 500])
def test_two_stage_tree_is_scikit_learns_full_tree(fine):
    rng = np.random.default_rng(0)
    h, w = 12, 14
    X = rng.normal(size=(h * w, 5))
    X[: h * w // 2] += 2.0                                      # some structure, no ties
    tree = build_tree(X, grid_edges(h, w), fine_regions=fine)
    e = grid_edges(h, w)
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(h * w,) * 2).tocsr()
    for k in (2, 3, 5, 8, 13):
        ref = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=A + A.T,
                                      compute_full_tree=True).fit(X).labels_
        assert same_partition(cut(tree, k), ref), k


def test_cut_counts_sizes_and_lift():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    tree = build_tree(X, grid_edges(10, 20), fine_regions=50)
    lab = cut(tree, 6)
    assert lab.max() == 5 and np.all(np.diff(np.bincount(lab)) <= 0)      # largest entity first
    lifted = cut(tree, 12, min_size=25)
    assert np.bincount(lifted).min() >= 25 or lifted.max() == 0
    assert cut(tree, 1).max() == 0


def test_auto_k_finds_the_number_of_regions():
    rng = np.random.default_rng(2)
    h, w = 12, 18
    X = rng.normal(scale=0.05, size=(h, w, 4))
    X[:, 6:12] += 3.0
    X[:, 12:] -= 3.0
    tree = build_tree(X.reshape(-1, 4), grid_edges(h, w), fine_regions=40)
    assert auto_k(tree, 8) == 3 and cut(tree, 0, k_max=8).max() == 2


def test_boundary_term_follows_the_predictors_edges():
    rng = np.random.default_rng(3)
    h, w = 10, 12
    X = rng.normal(size=(h * w, 4))                       # no visible structure at all
    e = grid_edges(h, w)
    xa, xb = e[:, 0] % w, e[:, 1] % w
    strength = np.where((xa < 6) != (xb < 6), 50.0, 1.0)  # but the edges between columns 5 and 6 are "hard"
    # fine_regions above the cell count: the whole tree is built by the second stage, where the boundary term acts
    lab = cut(build_tree(X, e, fine_regions=h * w, strength=strength, beta=2.0), 2).reshape(h, w)
    assert same_partition(lab.ravel(), (np.arange(h * w) % w >= 6).astype(int))
    plain = cut(build_tree(X, e, fine_regions=h * w, strength=strength, beta=0.0), 2).reshape(h, w)
    assert not same_partition(plain.ravel(), (np.arange(h * w) % w >= 6).astype(int))


def test_windows_cover_every_frame_and_share_the_overlap():
    for t in (1, 5, 16, 17, 29, 60):
        ws = windows(t, 16, 4)
        assert ws[0][0] == 0 and ws[-1][1] == t
        for (s0, e0), (s1, e1) in zip(ws, ws[1:]):
            assert e0 - s1 == 4 and s1 > s0


def test_link_keeps_ids_through_the_overlap():
    prev = np.array([[7, 7, 3], [7, 3, 3]])
    new = np.array([[1, 1, 0], [1, 0, 2]])
    ids, nxt = link(prev, new, 10)
    assert ids[1] == 7 and ids[0] == 3 and ids[2] == 10 and nxt == 11
    # an entity that appears only after the shared frames still gets an id
    ids, nxt = link(prev, new, 10, k_new=5)
    assert len(ids) == 5 and list(ids[2:]) == [10, 11, 12] and nxt == 13


def test_stability_with_still_frames():
    lab = np.zeros((3, 4, 5), int)
    lab[2, :, 3:] = 1
    back = [np.zeros((4, 5, 2), np.float32)] * 2
    assert stability(lab, back) == pytest.approx((1 + 12 / 20) / 2)


def test_border_ring_takes_its_inner_neighbours_labels():
    assert border_cells(10, 12, 1) == 1 and border_cells(4, 12, 1) == 0 and border_cells(10, 12, 0) == 0
    lab = np.arange(12).reshape(1, 3, 4)
    out = pad_border(lab, 1)
    assert out.shape == (1, 5, 6) and np.array_equal(out[0, 1:-1, 1:-1], lab[0])
    assert out[0, 0, 0] == lab[0, 0, 0] and out[0, -1, 2] == lab[0, -1, 1]
