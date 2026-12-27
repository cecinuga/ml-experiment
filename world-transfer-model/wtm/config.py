"""Configuration: these defaults, a TOML file on top, `--set section.key=value` on top of that."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stwm_utils.config import load_config as _load

MODELS = ("token", "field", "judge")


@dataclass
class RunCfg:
    name: str = ""              # MLflow name of the run; "" = <model>-<variant>-seed<n>
    seed: int = 0               # weights and training scenes
    threads: int = 0            # torch CPU threads, 0 = all cores
    bfloat16: bool = False      # half precision: faster on CPUs with AMX or AVX512-BF16, slower on others
    ckpt_dir: str = "checkpoints"
    tracking_uri: str = "sqlite:////home/cecinuga/.training/mlflow.db"      # "" = MLFLOW_TRACKING_URI if set, else ../mlruns/mlflow.db
    experiment: str = "world-transfer-model"


@dataclass
class ModelCfg:
    kind: str = "token"         # "token" = proposal A, "field" = proposal B, "judge" = the ruler of evaluate.py
    whole_world: bool = False   # ablation: every object gets the average of the whole bank, not its own matches
    # Field model: the output is the input times a gain, with new paint only where it asks for it. False = everything is
    # painted anew, an ablation
    keep_input: bool = True


@dataclass
class DataCfg:
    worlds: int = 100           # worlds the training scenes come from
    bank_per_purpose: int = 5   # entities of each purpose in a world's bank
    k: int = 4                  # entities retrieved per object
    # Share of the training objects whose best match is a damaged cut-out of the target object itself. 1 teaches the
    # network to draw the entity it is given; 0 (only other entities of the kind) teaches it to draw their average.
    follow: float = 1.0
    variety: float = 3.0        # how much objects of a kind differ; 3 = as much as in COCO photos
    # Field model: erase the target's shadows from the training inputs and draw rough ones under the pasted objects.
    # False leaves the answer's own shadows in the input, an ablation
    fake_shadows: bool = True
    batch_worlds: int = 8       # worlds per step
    scenes_per_world: int = 4   # scenes of each


@dataclass
class TrainCfg:
    steps: int = 3000
    lr: float = 2e-3            # peak, after the warm-up; then a cosine down to 5% of it
    warmup: int = 200
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    object_weight: float = 4.0  # extra weight of the picture's error where objects are or were
    w_cover: float = 0.5        # the output's objects cover the pixels they should: position, size and outline
    w_rebuild: float = 0.5      # token model: a cut-out of the bank survives encoding and decoding
    log_every: int = 50
    eval_every: int = 1000


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    @property
    def run_name(self) -> str:
        """The configured name, or one that says what tells the runs of a comparison apart."""
        d = self.data
        variant = "".join(text for text, on in (
            ("-whole-world", self.model.whole_world), ("-repaint", not self.model.keep_input),
            ("-leaked-shadows", not d.fake_shadows), (f"-follow{d.follow:g}", d.follow != DataCfg.follow),
            (f"-variety{d.variety:g}", d.variety != DataCfg.variety),
            (f"-{d.worlds}worlds", d.worlds != DataCfg.worlds),
        ) if on)
        return self.run.name or f"{self.model.kind}{variant}-seed{self.run.seed}"


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Defaults, then the TOML file, then each "section.key=value" override. Raises ValueError on a bad value."""
    cfg = _load(path, overrides, cls=Config)
    if cfg.model.kind not in MODELS:
        raise ValueError(f"model.kind is {cfg.model.kind!r}: use one of {', '.join(MODELS)}")
    if cfg.train.steps < 1 or cfg.data.worlds < 1:
        raise ValueError("train.steps and data.worlds must be at least 1")
    return cfg
