"""v0.2's configuration: the sections every version shares (stwm_utils.config), plus `entity` and `affinity`.

`entity` holds the defaults of the per-entity transfer (each one is also a stylize.py option);
`affinity` trains the optional neighbour predictor (`train.py affinity`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

from stwm_utils.config import Config as SharedConfig
from stwm_utils.config import load_config as _load


@dataclass
class EntityCfg:
    # how many entities
    entities: int = 8             # content entities per window; 1 = v0.1's single map; 0 = automatic (persistence)
    style_entities: int = 8       # painting entities; 0 = automatic
    max_auto: int = 16            # largest number an automatic cut may pick
    min_style_cells: int = 192    # painting entities smaller than this merge into their parent (one Gaussian needs
                                  # about as many samples as the latent has dimensions)
    min_cells: int = 0            # the same for content entities, counted per window (0 = off)
    fine_regions: int = 512       # regions scikit-learn's Ward stops at before the exact top of the tree is built
    border: int = 1               # cells at each frame edge left out of the tree, then given their inner neighbour's
                                  # entity: the encoder's zero padding makes them look alike (0 = keep them)
    # time
    window: int = 16              # frames per space-time tree
    overlap: int = 4              # frames neighbouring windows share; their entities are linked through them
    flow_links: bool = True       # link each cell to where its optical flow lands in the next frame
    # memberships
    walk_steps: int = 24          # random-walk steps that soften entity edges (0 = hard edges)
    temporal: float = 0.8         # weight of the previous frame's memberships, carried along the flow (0 = off)
    # transport
    cov_blend: float = 1.0        # 1 = move each entity's mean only, with the clip's covariance map (v0.2a);
                                  # 0 = full per-entity Gaussian maps; in between, a blend of the two covariances
    cov_shrink: float = 192.0     # tau: entity covariances are pulled toward the whole side's, weight n / (n + tau)
    max_gain: float = 0.0         # cap on how much the map may amplify small changes (0 = no cap)
    position_weight: float = 0.0  # share of the matching cost given to where entities sit in the frame (0 to 1)
    unbalanced: float = 0.0       # share of each painting entity's area that may go unused (0 = balanced, < 1)
    # colour finish
    colour_mode: str = "global"   # "global": one MKL map (as v0.1); "entity": each entity toward its painting regions
    guided_radius: int = 8        # pixels: guided-filter radius that snaps memberships to the frame's edges
    guided_eps: float = 1e-3
    # predictability affinity (optional)
    affinity: str = ""            # neighbour predictor checkpoint from `train.py affinity`; "" = plain Ward
    affinity_weight: float = 2.0  # beta: how much a hard-to-predict boundary raises the cost of merging across it
                                  # (2 grouped best on BSDS500, see README)


@dataclass
class AffinityCfg:
    hidden: int = 96              # 192 -> hidden -> 192 per direction, 4 directions: 0.15M weights at 96
    steps: int = 3000
    batch_clips: int = 8
    lr: float = 2e-3
    weight_decay: float = 0.01
    warmup: int = 100
    painting_ratio: float = 0.3
    log_every: int = 10
    eval_every: int = 250
    ckpt_every: int = 1000
    val_clips: int = 8


@dataclass
class Config(SharedConfig):
    entity: EntityCfg = field(default_factory=EntityCfg)
    affinity: AffinityCfg = field(default_factory=AffinityCfg)


ENTITY_KEYS = tuple(f.name for f in fields(EntityCfg))


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the TOML file, then each "section.key=value" override."""
    return _load(path, overrides, Config)
