"""Which entity of the active world replaces which entity of the scene: top-k by purpose, then a joint selection.

    max over c_1 ... c_n of   sum_i sim(p_i, p_{c_i})  +  beta · 2 / (n - 1) · sum_{i<j} compat(c_i, c_j)

This is the document's objective but for the factor 2 / (n - 1). A scene of n entities has n similarities and
n (n - 1) / 2 pairs, so without it beta would mean something else in every scene. All combinations are k^n, so a beam
search keeps the best few prefixes. A beam as wide as k^n is exact.
"""

from __future__ import annotations

import torch
from torch import Tensor


def top_k(query: Tensor, keys: Tensor, allowed: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The k keys most similar to each query: similarities and indices, both (n, k), the best first.

    query (n, D) and keys (m, D) have unit length. allowed: (n, m) bool. With fewer than k allowed keys the rest of the
    row has similarity -inf."""
    similarity = (query @ keys.T).masked_fill(~allowed, float("-inf"))
    return similarity.topk(min(k, keys.shape[0]), dim=1)


def joint_selection(similarity: Tensor, kind: Tensor, compat: Tensor, beta: float, beam: int = 32) -> Tensor:
    """Choose one candidate for every entity, all together. Returns (n,) positions in 0..k-1.

    similarity: (n, k). kind: (n, k), the kind of each candidate. compat: (kinds, kinds), how much two kinds appear
    together in the world. beam 1 is greedy. The entities that are easiest to match come first: with a narrow beam an
    early mistake costs the most."""
    n, k = similarity.shape
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=similarity.device)
    second = similarity[:, 1] if k > 1 else torch.full_like(similarity[:, 0], float("-inf"))
    order = (similarity[:, 0] - second).argsort(descending=True, stable=True)
    pair = beta * 2 / max(n - 1, 1)
    score = similarity.new_zeros(1)                             # of each prefix in the beam
    chosen = torch.zeros(1, 0, dtype=torch.long, device=similarity.device)          # (beam, entities so far)
    kinds = torch.zeros(1, 0, dtype=torch.long, device=similarity.device)
    for i in order.tolist():
        gain = compat[kinds][:, :, kind[i]].sum(1)              # (beam, k): with all that is chosen already
        total = score[:, None] + similarity[i] + pair * gain
        score, best = total.flatten().topk(min(beam, total.numel()))
        prefix, candidate = best // k, best % k
        chosen = torch.cat([chosen[prefix], candidate[:, None]], 1)
        kinds = torch.cat([kinds[prefix], kind[i][candidate][:, None]], 1)
    out = torch.empty(n, dtype=torch.long, device=similarity.device)
    out[order] = chosen[0]
    return out
