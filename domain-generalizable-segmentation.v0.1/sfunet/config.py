"""Configuration: these dataclasses' defaults, a TOML file on top, `--set section.key=value` on top of that.

    [run]     name, seed, threads, checkpoints
    [model]   SF-InstUNet or the plain U-Net baseline, and its size
    [data]    batch size, style augmentation, unknown objects
    [train]   optimiser and loss weights
    [eval]    how often, and on how many images
    [mlflow]  where the run is recorded, and how often

Every value is recorded as a parameter of the MLflow run, as section.key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stwm_utils.config import load_config as _load


@dataclass
class RunCfg:
    name: str = ""              # MLflow name of the run; "" = <model>-aug<0|1>-seed<n>
    seed: int = 0               # weights, scenes, styles and noise
    threads: int = 1            # torch CPU threads, 0 = all cores. The published runs used 1, one process per seed
    ckpt_dir: str = "checkpoints"


@dataclass
class ModelCfg:
    kind: str = "sf"            # "sf" = SF-InstUNet, "plain" = the baseline: a plain U-Net with the same heads
    widths: list[int] = field(default_factory=lambda: [16, 32, 64, 128])   # channels per level, four levels
    skip_drop: float = 0.2      # sf: how often a firewall drops an image's whole skip in training
    aspp: bool = False          # dilated context at the bottleneck, for images much larger than 64 px


@dataclass
class DataCfg:
    batch: int = 16             # scenes per step; the network sees two views of each, so 2 x batch images
    style_aug: bool = True      # each view gets its own random style; False = the two views look the same
    unknown: bool = False       # paste random blobs labelled "unknown object" as one more class


@dataclass
class TrainCfg:
    steps: int = 800
    lr: float = 2e-3            # peak of the one-cycle schedule
    weight_decay: float = 1e-4
    grad_clip: float = 10.0     # gradient norm
    ramp: float = 0.2           # share of the steps over which the consistency terms grow from 0 to their weight
    w_js: float = 1.0           # sf: the two views' class maps agree
    w_centre: float = 10.0      # sf: ... their centre heatmaps
    w_offset: float = 0.1       # sf: ... their offsets
    w_feature: float = 0.1      # sf: ... their deepest features
    w_whitening: float = 0.1    # sf: channel covariances that change with the style go to 0


@dataclass
class EvalCfg:
    every: int = 200            # steps between two scores on held-out images of the training domain
    images: int = 128           # images per score, here and per domain at the end


@dataclass
class MlflowCfg:
    # "" = the environment variable MLFLOW_TRACKING_URI if it is set, else the SQLite file ../mlruns/mlflow.db,
    # one store for the whole repository
    tracking_uri: str = ""
    experiment: str = "domain-generalizable-segmentation.v0.1"
    log_every: int = 10         # steps between two points of the training curves


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    mlflow: MlflowCfg = field(default_factory=MlflowCfg)

    @property
    def run_name(self) -> str:
        """The configured name, or one that says what tells the runs of a comparison apart."""
        unknown = "-unknown" if self.data.unknown else ""
        return self.run.name or f"{self.model.kind}{unknown}-aug{int(self.data.style_aug)}-seed{self.run.seed}"


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the TOML file, then each "section.key=value" override. Raises ValueError on a bad value."""
    cfg = _load(path, overrides, cls=Config)
    if cfg.model.kind not in ("sf", "plain"):
        raise ValueError(f"model.kind is {cfg.model.kind!r}: use 'sf' or 'plain'")
    if len(cfg.model.widths) != 4:
        raise ValueError(f"model.widths has {len(cfg.model.widths)} values: give one per level, four in all")
    for key, value, least in (("train.steps", cfg.train.steps, 2), ("data.batch", cfg.data.batch, 1),
                              ("eval.every", cfg.eval.every, 1), ("eval.images", cfg.eval.images, 1),
                              ("mlflow.log_every", cfg.mlflow.log_every, 1)):
        if value < least:
            raise ValueError(f"{key} is {value}: it must be at least {least}")
    return cfg
