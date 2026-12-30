"""The purpose of an entity, "what are you for, here?", without labels and without gradient descent.

A purpose has three parts, side by side in one vector:

* what the entity looks like, as a pretrained network sees it. A bus and a train look related whatever is around them;
* what its place in the scene says about it. The second part comes from canonical correlation analysis (Hotelling,
  1936). Take what an entity looks like (x) and what is around it (y: the mean look of the other objects and regions,
  where it stands and how large it is). CCA finds the directions of x and of y that agree the most over all entities.
  They are the part of an entity that its surroundings explain: the distributional hypothesis of linguistics, "you shall
  know a word by the company it keeps", for things. The two readings are added, each direction weighted by how well it
  agrees, so the same car says something else on a road and in a museum;
* how high in the picture it is. Seen without its colours a sky is much like a sea; that it is above everything is most
  of what a sky is for.

Similarities of purposes only *rank* entities. They never weigh them, which would be attention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .entities import Entities
from .pretrained import FEATURES

LOOKS = 64                              # principal components of the looks that CCA works with
RIDGE = 0.1                             # of CCA, times the mean variance: rare directions do not count
CONTEXT = 2 * (LOOKS + 1) + 5
HEIGHT = 1.2                            # radians from the middle to the top of the picture


class Purpose(nn.Module):
    """Entities -> (N, 1280 + size + 2) purposes of unit length. All its numbers are solved for once, by `fit`."""

    def __init__(self, size: int = 16, scene_weight: float = 0.5, height_weight: float = 0.5):
        super().__init__()
        self.scene_weight, self.height_weight = scene_weight, height_weight
        self.register_buffer("look_mean", torch.zeros(FEATURES))
        self.register_buffer("look_axes", torch.zeros(FEATURES, LOOKS))
        self.register_buffer("context_mean", torch.zeros(CONTEXT))
        self.register_buffer("itself", torch.zeros(LOOKS, size))
        self.register_buffer("around", torch.zeros(CONTEXT, size))
        self.register_buffer("agreement", torch.zeros(size))                # the canonical correlations, 0 to 1

    @torch.no_grad()
    def fit(self, e: Entities) -> Tensor:
        """Solve for the directions on the entities of whole scenes. Returns the canonical correlations."""
        look = e.look.float()
        self.look_mean.copy_(look.mean(0))
        centred = look - self.look_mean
        values, axes = torch.linalg.eigh(centred.T @ centred / len(look))
        self.look_axes.copy_(axes[:, -LOOKS:] / values[-1].clamp_min(1e-9).sqrt())
        x, y = centred @ self.look_axes, self.context(e)
        self.context_mean.copy_(y.mean(0))
        y = y - self.context_mean
        root_x, root_y = _inverse_root(x.T @ x / len(x)), _inverse_root(y.T @ y / len(y))
        u, r, vt = torch.linalg.svd(root_x @ (x.T @ y / len(x)) @ root_y, full_matrices=False)
        size = len(self.agreement)
        self.agreement.copy_(r[:size])
        self.itself.copy_(root_x @ u[:, :size] * r[:size])
        self.around.copy_(root_y @ vt[:size].T * r[:size])
        return self.agreement

    def context(self, e: Entities) -> Tensor:
        """(N, CONTEXT): the mean look of the other regions and of the other objects, and the entity's own place."""
        look = (e.look.float() - self.look_mean) @ self.look_axes
        scenes, out = int(e.scene.max()) + 1, []
        for kind in (e.region, ~e.region):
            mine = kind.float()[:, None]
            total = look.new_zeros(scenes, LOOKS).index_add_(0, e.scene, look * mine)
            count = look.new_zeros(scenes, 1).index_add_(0, e.scene, mine)
            others = count[e.scene] - mine
            out += [(total[e.scene] - look * mine) / others.clamp_min(1), (others > 0).float()]
        return torch.cat([*out, place(e.box, e.region)], 1)

    @torch.no_grad()
    def forward(self, e: Entities) -> Tensor:
        """The entities must be all those of their scenes: a purpose depends on who else is there."""
        look = e.look.float()
        here = (look - self.look_mean) @ self.look_axes @ self.itself + (self.context(e) - self.context_mean) @ self.around
        angle = HEIGHT * (e.box[:, 1] + e.box[:, 3] - 1)
        high = torch.stack([angle.cos(), angle.sin()], 1)           # so that a dot product compares heights
        parts = [F.normalize(look, dim=1), self.scene_weight * F.normalize(here, dim=1), self.height_weight * high]
        return torch.cat(parts, 1) / (1 + self.scene_weight ** 2 + self.height_weight ** 2) ** 0.5


def place(box: Tensor, region: Tensor) -> Tensor:
    """(N, 5): log size, log aspect, centre x, foot y, and whether it is a region."""
    w, h = (box[:, 2] - box[:, 0]).clamp_min(1e-3), (box[:, 3] - box[:, 1]).clamp_min(1e-3)
    return torch.stack([(w * h).log() / 2 + 1, (w / h).log(), box[:, 0] + box[:, 2] - 1, 2 * box[:, 3] - 1,
                        region.float()], 1)


def _inverse_root(cov: Tensor) -> Tensor:
    """(cov + ridge)^(-1/2) of a symmetric matrix."""
    values, axes = torch.linalg.eigh(cov)
    return axes @ torch.diag((values.clamp_min(0) + RIDGE * cov.diagonal().mean()) ** -0.5) @ axes.T
