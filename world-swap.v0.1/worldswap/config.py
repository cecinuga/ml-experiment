"""Every setting of a training run, with its default. A TOML file goes on top, `--set section.key=value` on
top of that (`stwm_utils.config.load_config`), and all of them end up as parameters of the MLflow run."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from .data import Augment
from .losses import LossWeights


@dataclass
class RunCfg:
    name: str = "street"        # name of the run in MLflow
    seed: int = 0
    threads: int = 0            # CPU threads of the training step; 0 = one per core
    device: str = "auto"        # "auto" (a GPU if there is one), "cpu", "cuda" or "mps"
    ckpt_dir: str = "checkpoints/street"


@dataclass
class DataCfg:
    train: str = "../datasets/street/train"     # packs written by scripts/get_street_data.py
    val: str = "../datasets/street/val"
    train_limit: int = 0        # use only the first photos; 0 = all
    val_limit: int = 0
    synthetic: bool = False     # draw toy streets into cache/ instead (smoke test, no download)
    workers: int = -1           # processes that prepare batches; -1 = 2 with a GPU, none on a CPU (see data.train_loader)
    rare: float = 0.05          # photos showing a class seen in fewer than this share of photos are drawn more often


@dataclass
class ModelCfg:
    width: float = 0.25         # channel multiplier; 0.25 is the published "n" size (3.4M weights)
    class_width: int = 80       # channels of the class branch; 80 fits the published COCO weights
    init: str = ""              # checkpoint to start from: one of ours, or a published yolov8*-seg.pt; "" = random


@dataclass
class TrainCfg:
    steps: int = 30_000
    batch: int = 16
    accumulate: int = 1         # batches per optimizer step: a larger effective batch in the same memory
    sizes: list[int] = field(default_factory=lambda: [224, 320, 416])       # image side, small to large
    shares: list[float] = field(default_factory=lambda: [0.4, 0.3, 0.3])    # share of the steps at each size
    lr: float = 2e-3
    body_lr: float = 1.0        # rate of everything but the last class layers, as a share of lr; lower it with model.init
    weight_decay: float = 0.01  # convolution weights only
    warmup: int = 500
    grad_clip: float = 10.0
    freeze: float = 0.0         # share of the steps during which the backbone stays as `model.init` left it
    keep_norms: bool = False    # batch norms keep the statistics of `model.init` instead of measuring each batch
    plain_tail: float = 0.1     # last share of the steps, trained on single photos instead of mosaics
    ema: float = 0.9998         # moving average of the weights: what is evaluated and kept
    precision: str = "auto"     # "auto" (whichever of the two is faster here), "bf16" or "fp32"
    log_every: int = 10
    eval_every: int = 1000
    ckpt_every: int = 500


@dataclass
class EvalCfg:
    size: int = 416             # long side of the photos
    batch: int = 16
    confidence: float = 0.01    # detections below this score are not worth ranking
    preview: int = 8            # photos drawn with their masks at every evaluation


@dataclass
class TrackCfg:
    uri: str = ""               # MLflow tracking URI; "" = $MLFLOW_TRACKING_URI, else ../mlruns/mlflow.db
    experiment: str = "world-swap.v0.1"
    system_every: int = 10      # seconds between CPU, RAM, disk and GPU readings; 0 = none
    log_model: bool = True      # store the best weights as an MLflow model at the end


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    data: DataCfg = field(default_factory=DataCfg)
    augment: Augment = field(default_factory=Augment)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    loss: LossWeights = field(default_factory=LossWeights)
    eval: EvalCfg = field(default_factory=EvalCfg)
    track: TrackCfg = field(default_factory=TrackCfg)

    def flat(self) -> dict[str, object]:
        """{"section.key": value}, the form MLflow wants parameters in."""
        return {f"{s}.{k}": v for s, section in dataclasses.asdict(self).items() for k, v in section.items()}
