"""Configuration: these defaults, a TOML file on top, `--set section.key=value` on top of that."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stwm_utils.config import load_config as _load


@dataclass
class RunCfg:
    name: str = "painter"       # MLflow name of the run, and of its checkpoint; the seed is added
    seed: int = 0               # weights, photos, crops, sizes of the pieces
    threads: int = 0            # torch CPU threads, 0 = all cores
    bfloat16: bool = False      # half precision: about 3 times faster on CPUs with AMX, slower on those without
    ckpt_dir: str = "checkpoints"
    tracking_uri: str = ""      # "" = MLFLOW_TRACKING_URI if set, else ../mlruns/mlflow.db
    experiment: str = "semantic-image-morphing"


@dataclass
class DataCfg:
    root: str = "dataset"       # holds train/ and val/, folders of photos of any kind
    drawn: bool = False         # fill `root` with drawn pictures if it is empty (smoke run and tests)
    size: int = 128             # side of the training crops, a multiple of 16
    zoom: float = 0.5           # a crop covers this share of the photo's short side or more
    turn: float = 12.0          # degrees: largest rotation of a crop
    workers: int = 1            # processes that read photos; 0 = the training process itself


@dataclass
class ModelCfg:
    width: int = 128            # channels at a quarter of the resolution; half of it at one half, a quarter at full
    blocks: int = 4             # residual blocks at a quarter of the resolution; 2 at each of the others


@dataclass
class LossCfg:
    same: float = 0.5           # weight of the pairs with a known answer: two crops of one photo
    shape: float = 8.0          # weight of A's shape at keep = 1; it falls to 0 with keep
    texture: float = 0.5        # weight of B's textures
    colour: float = 2.0         # weight of B's colours


@dataclass
class TrainCfg:
    steps: int = 2600
    batch_size: int = 8
    same_share: float = 0.25    # share of the batch that has a known answer
    pieces_max: int = 6         # largest `pieces` in training, in cells; the smallest is 0
    lr: float = 5e-4            # after the warm-up; a cosine takes it down to lr_min
    lr_min: float = 1e-5
    warmup: int = 50            # steps
    weight_decay: float = 1e-4
    grad_clip: float = 5.0      # largest norm of the gradient
    log_every: int = 20         # steps
    eval_every: int = 200       # steps


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    @property
    def run_name(self) -> str:
        return f"{self.run.name}-seed{self.run.seed}"


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the TOML file, then each "section.key=value" override. Raises ValueError on a bad value."""
    cfg = _load(path, overrides, cls=Config)
    if cfg.data.size < 32 or cfg.data.size % 16:
        raise ValueError(f"data.size is {cfg.data.size}: use a multiple of 16, at least 32")
    if not 0 < cfg.data.zoom <= 1:
        raise ValueError("data.zoom is a share of the photo: more than 0, at most 1")
    if cfg.model.width < 4 or cfg.model.width % 4:
        raise ValueError("model.width must be a multiple of 4")
    if cfg.train.steps < 1 or cfg.train.batch_size < 2 or cfg.train.pieces_max < 0:
        raise ValueError("train.steps must be at least 1, train.batch_size at least 2, train.pieces_max at least 0")
    if not 0 < cfg.train.same_share < 1:
        raise ValueError("train.same_share is a share of the batch: more than 0, less than 1")
    return cfg
