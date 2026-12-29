"""Configuration: these defaults, a TOML file on top, `--set section.key=value` on top of that."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stwm_utils.config import load_config as _load


@dataclass
class RunCfg:
    name: str = ""              # MLflow name of the run, and of its checkpoint; "" = one that says what differs
    seed: int = 0               # weights, order of the photos, augmentation, noise
    threads: int = 0            # torch CPU threads, 0 = all cores
    bfloat16: bool = False      # half precision: 2 to 5 times faster on CPUs with AMX, slower on those without
    ckpt_dir: str = "checkpoints"
    tracking_uri: str = ""      # "" = MLFLOW_TRACKING_URI if set, else ../mlruns/mlflow.db
    experiment: str = "semantic-image-morphing"


@dataclass
class DataCfg:
    root: str = "dataset"       # holds train/, val/ and test/, each with one folder of photos per domain
    drawn: bool = False         # fill `root` with drawn cars and dogs if it is empty (smoke run and tests)
    image_size: int = 64        # side of the square pictures the network sees: 64 or 128
    flip: float = 0.5           # chance of a mirrored picture
    crop_area: float = 0.9      # a training crop covers this share of the photo's area or more
    jitter: float = 0.0         # largest change of brightness, contrast and saturation; 0.1 is mild
    workers: int = 2            # processes that read photos; 0 = the training process itself


@dataclass
class ModelCfg:
    latent_dim: int = 128       # d, the numbers a picture is squeezed into; use 256 with image_size = 128
    width: int = 32             # channels of the first block; every block after it doubles them


@dataclass
class LossCfg:
    beta: float = 1.0           # weight of the KL divergence once the warm-up is over
    warmup: float = 0.15        # share of the epochs in which beta grows from 0
    perceptual: float = 0.0     # weight of the VGG16 term, in the units of the squared error; 0 = off, no download


@dataclass
class TrainCfg:
    epochs: int = 100           # one epoch shows every photo of the smaller domain once, and as many of the other
    batch_size: int = 64
    lr: float = 1e-3            # at the start; a cosine takes it down to lr_min
    lr_min: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0      # largest norm of the gradient
    log_every: int = 50         # steps
    eval_every: int = 10        # epochs


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    @property
    def run_name(self) -> str:
        """The configured name, or one that says what tells the runs of a comparison apart."""
        perceptual = f"-perceptual{self.loss.perceptual:g}" if self.loss.perceptual else ""
        return self.run.name or (f"vae{self.data.image_size}-d{self.model.latent_dim}-beta{self.loss.beta:g}"
                                 f"{perceptual}-seed{self.run.seed}")


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the TOML file, then each "section.key=value" override. Raises ValueError on a bad value."""
    cfg = _load(path, overrides, cls=Config)
    size = cfg.data.image_size
    if size < 16 or size & (size - 1):
        raise ValueError(f"data.image_size is {size}: the blocks halve it down to 4, so use a power of two from 16 up")
    if not 0 < cfg.data.crop_area <= 1:
        raise ValueError("data.crop_area is a share of the photo: more than 0, at most 1")
    if not 0 <= cfg.loss.warmup <= 1:
        raise ValueError("loss.warmup is a share of the epochs: 0 to 1")
    if cfg.loss.beta < 0 or cfg.loss.perceptual < 0:
        raise ValueError("loss.beta and loss.perceptual can't be negative")
    if cfg.train.epochs < 1 or cfg.train.batch_size < 2:
        raise ValueError("train.epochs must be at least 1 and train.batch_size at least 2 (batch norm needs a spread)")
    return cfg
