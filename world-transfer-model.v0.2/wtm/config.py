"""Configuration: these defaults, a TOML file on top, `--set section.key=value` on top of that."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stwm_utils.config import load_config as _load


@dataclass
class RunCfg:
    name: str = ""              # MLflow name of the run; "" = wtm-<what differs>-seed<n>
    seed: int = 0               # weights, batches and augmentations
    threads: int = 0            # torch CPU threads, 0 = all cores
    device: str = "auto"        # "cpu", "cuda", or "auto" = cuda when there is one
    precision: str = "auto"     # "float32", "bfloat16", or "auto" = bfloat16 where the hardware multiplies it (docs/usage.md)
    ckpt_dir: str = "checkpoints"
    tracking_uri: str = ""      # "" = MLFLOW_TRACKING_URI if set, else ../mlruns/mlflow.db
    experiment: str = "world-transfer-model-v0.2"


@dataclass
class DataCfg:
    dir: str = "dataset"        # written by scripts/get_dataset.py; ../world-transfer-model/dataset has the same format
    cache_dir: str = "cache"    # what the frozen networks say about every photo, computed once
    train_scenes: int = 200     # photos of each world to train on, at most; -1 = all there are
    val_scenes: int = 40        # ... and to validate on
    scene_side: int = 256       # px of the square scene; a multiple of 64
    crop_side: int = 128        # px of the canvas an entity is cut out on
    max_objects: int = 8        # entities of a scene, the largest first
    max_regions: int = 4
    # The document's threshold for entities inside entities: an object whose longer side is below this share of the
    # scene's is not an entity of its own, it stays part of what is behind it
    min_side: float = 0.1


@dataclass
class ModelCfg:
    width: int = 96                 # of the World Transfer Model
    blocks: int = 8                 # half of them at half the resolution
    purpose: int = 16               # numbers in the part of a purpose that the scene explains (closed form, not trained)
    scene_weight: float = 0.5       # of that part, against what the entity looks like
    height_weight: float = 0.5      # and of how high in the picture it is
    align: bool = True              # turn and mirror the reference into the input's pose before the network, in closed form


@dataclass
class TransferCfg:
    steps: int = 1000
    batch: int = 32                 # entities per step, each put back in its own place and in another one's
    # The first batches are kept and used again and again. What the frozen encoder says about them is most of the work of
    # a step on a CPU. 0 = always new ones, for a GPU
    pool: int = 150
    lr: float = 2e-3                # peak, after the warm-up; then a cosine down to 5% of it
    warmup: int = 100
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    region_share: float = 0.3       # of a batch: regions such as road or sky; the rest are objects
    damage: float = 0.5             # share of the objects that lose a piece, as things seen behind others do
    turn: float = 12.0              # degrees an object may be turned by before it has to be put back
    patch: int = 8                  # cells: side of the piece of each entity that is decoded to compare its pixels
    w_shape: float = 0.2            # transparency, against colours, in the self-reconstruction
    w_keep: float = 0.2             # the same in another entity's place, where the shape must stay that of the reference
    w_light: float = 0.1            # the document's lambda_l
    w_pose: float = 0.1             # the document's lambda_p
    log_every: int = 20
    eval_every: int = 250


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    transfer: TransferCfg = field(default_factory=TransferCfg)

    @property
    def run_name(self) -> str:
        """The configured name, or one that says what tells the runs of a comparison apart."""
        t = self.transfer
        variant = "".join(text for text, on in (
            ("-no-light-loss", t.w_light == 0), ("-no-pose-loss", t.w_pose == 0),
            ("-no-keep", t.w_keep == 0),
            ("-no-align", not self.model.align), ("-no-damage", t.damage == 0),
        ) if on)
        return self.run.name or f"wtm{variant}-seed{self.run.seed}"


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the TOML file, then each "section.key=value" override. Raises ValueError on a bad value."""
    cfg = _load(path, overrides, cls=Config)
    if cfg.transfer.steps < 1 or 0 in (cfg.data.train_scenes, cfg.data.val_scenes):
        raise ValueError("transfer.steps must be at least 1, data.train_scenes and data.val_scenes too, or -1 for all")
    if cfg.data.scene_side % 64:
        raise ValueError("data.scene_side must be a multiple of 64")
    if cfg.run.precision not in ("auto", "float32", "bfloat16"):
        raise ValueError('run.precision must be "auto", "float32" or "bfloat16"')
    return cfg
