"""MLflow side of a run: where it is stored and how numbers get there without slowing the training.

By default everything goes to one SQLite file at the root of the repository, `../mlruns/mlflow.db`, so that a
single `mlflow ui` shows the runs of every folder. A tracking URI in the config, or `MLFLOW_TRACKING_URI`,
sends them to a server instead.

Metrics are buffered and written every few seconds as one transaction: a database commit per training step
would cost more than it tells.
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

# MLflow reports anonymous usage statistics unless told not to. A training run has no reason to call home;
# setting the variable to "false" before starting turns them back on.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
import torch  # noqa: E402
from mlflow.entities import Metric  # noqa: E402
from mlflow.models import ModelSignature  # noqa: E402
from mlflow.types import Schema, TensorSpec  # noqa: E402

from .config import TrackCfg  # noqa: E402
from .model import Segmenter  # noqa: E402

STORE = Path("../mlruns")       # relative to this folder, like every path of the configs
FLUSH_SECONDS = 5.0


def local_uri() -> str:
    """The repository's own SQLite file."""
    return f"sqlite:///{(STORE / 'mlflow.db').resolve()}"


def tracking_uri(cfg: TrackCfg) -> str:
    """The config wins, then the environment, then the repository's own store."""
    return cfg.uri or os.environ.get("MLFLOW_TRACKING_URI") or local_uri()


@contextmanager
def _one_at_a_time(lock: Path) -> Iterator[None]:
    """Let one process at a time create the store: MLflow 3.19 builds its tables without a lock, and runs started
    together on a new store crash. Every folder of the repository locks the same file. No lock on Windows."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    with open(lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def open_experiment(cfg: TrackCfg) -> str:
    """Select the experiment, creating it if needed. Returns its id."""
    uri = tracking_uri(cfg)
    local = uri == local_uri()
    if local:
        STORE.mkdir(exist_ok=True)
        (STORE / ".gitignore").write_text("*\n")
    mlflow.set_tracking_uri(uri)
    with _one_at_a_time(STORE / "connect.lock") if local else nullcontext():
        if mlflow.get_experiment_by_name(cfg.experiment) is None:
            # next to a local database MLflow would put files into ./mlruns of whatever folder started the run
            files = (STORE / "artifacts" / cfg.experiment).resolve().as_uri() if local else None
            mlflow.create_experiment(cfg.experiment, artifact_location=files)
    return mlflow.set_experiment(cfg.experiment).experiment_id


def environment() -> dict[str, str]:
    """What the numbers of a run depend on besides its config."""
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    cpu = next((line.split(":")[1].strip() for line in _lines("/proc/cpuinfo") if line.startswith("model name")), platform.processor())
    tags = {"commit": git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain", "-uno") else ""),
            "cpu": cpu, "threads": str(torch.get_num_threads()), "torch": torch.__version__, "python": platform.python_version()}
    if torch.cuda.is_available():
        tags["gpu"] = torch.cuda.get_device_name()
    return tags


def _lines(path: str) -> list[str]:
    return Path(path).read_text().splitlines() if Path(path).exists() else []


def peak_memory_gb() -> float:
    """Largest resident memory this process ever had (Linux); 0 elsewhere."""
    return next((int(line.split()[1]) / 2 ** 20 for line in _lines("/proc/self/status") if line.startswith("VmHWM")), 0.)


class _Tensors(torch.nn.Module):
    """The segmenter with plain outputs: boxes (B, A, 4) in pixels, class scores (B, A, C) in 0-1, mask coefficients
    (B, A, 32), prototypes (B, 32, H / 4, W / 4)."""

    def __init__(self, model: Segmenter):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        raw = self.model(images)
        return self.model.decode_boxes(raw) * raw.strides[:, None], raw.scores.sigmoid(), raw.coefs, raw.protos


class Tracker:
    """One MLflow run as a context manager. Leaving it through an exception marks the run as failed, Ctrl-C as
    killed; passing the `run_id` of an earlier run continues that run."""

    def __init__(self, cfg: TrackCfg, name: str, params: dict[str, object], run_id: str | None = None):
        self.cfg, self.name, self.params, self.resumed = cfg, name, params, run_id
        self._buffer: list[Metric] = []
        self._flushed = time.monotonic()

    def __enter__(self) -> "Tracker":
        experiment = open_experiment(self.cfg)
        if self.cfg.system_every:
            mlflow.set_system_metrics_sampling_interval(self.cfg.system_every)
        self.run = mlflow.start_run(run_id=self.resumed, experiment_id=experiment, run_name=None if self.resumed else self.name,
                                    log_system_metrics=self.cfg.system_every > 0)
        self.id, self.client = self.run.info.run_id, mlflow.MlflowClient()
        if not self.resumed:                                    # MLflow refuses to change a parameter
            mlflow.log_params(self.params)
        mlflow.set_tags(environment())
        return self

    def __exit__(self, kind, *_) -> None:
        self.flush()
        status = "FINISHED" if kind is None else "KILLED" if issubclass(kind, KeyboardInterrupt) else "FAILED"
        mlflow.end_run(status)

    def metrics(self, step: int, values: dict[str, float]) -> None:
        now = int(time.time() * 1000)
        self._buffer += [Metric(k, float(v), now, step) for k, v in values.items() if np.isfinite(v)]
        if time.monotonic() - self._flushed > FLUSH_SECONDS:
            self.flush()

    def flush(self) -> None:
        for i in range(0, len(self._buffer), 1000):             # the largest batch MLflow accepts
            self.client.log_batch(self.id, metrics=self._buffer[i:i + 1000])
        self._buffer, self._flushed = [], time.monotonic()

    def image(self, key: str, rgb: np.ndarray, step: int) -> None:
        """rgb: (H, W, 3) uint8. Images of one key form a time line in the run's page."""
        mlflow.log_image(rgb, key=key, step=step, synchronous=True)

    def file(self, path: Path, folder: str) -> None:
        mlflow.log_artifact(str(path), folder)

    def model(self, model: Segmenter, side: int, names: tuple[str, ...]) -> None:
        """Store the network as an MLflow model named "segmenter": a traced graph, so loading it runs no pickled
        code and needs neither this repository nor its classes. Input: float RGB in 0-1, square, `side` px."""
        example = np.zeros((1, 3, side, side), np.float32)
        signature = ModelSignature(Schema([TensorSpec(example.dtype, example.shape)]))
        mlflow.pytorch.log_model(_Tensors(model), name="segmenter", input_example=example, signature=signature,
                                 serialization_format="pt2", pip_requirements=[f"torch=={torch.__version__.split('+')[0]}", f"numpy=={np.__version__}"],
                                 metadata={"classes": list(names)},
                                 validate_serving_input=False)     # model servers want one output, a segmenter has four

    def tags(self, **values: object) -> None:
        mlflow.set_tags(values)
