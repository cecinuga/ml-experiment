"""Where and how a training run is recorded in MLflow.

training.py logs numbers and pictures with MLflow's own calls; what surrounds them is here: picking
the store, opening the run with everything needed to repeat it, and the closing numbers. Design rules:

* It works with no server and no setup: without a tracking URI, runs go to one SQLite file at the
  repository's root, which `mlflow ui` can show while they train.
* The standard MLflow variables decide the rest (MLFLOW_TRACKING_URI, and the user, password or token
  of a remote server), so no address or secret is ever written in a config.
* Recording never touches the training: it draws no random number (tests/test_training.py).
"""

from __future__ import annotations

import dataclasses
import os
import platform
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow
import torch

from .config import Config, MlflowCfg

SQLITE = "sqlite:///"
DEFAULT_URI = SQLITE + "../mlruns/mlflow.db"        # relative to this version's folder, as every path in a config


def connect(cfg: MlflowCfg) -> str:
    """Point MLflow at the configured store and experiment, creating them if needed. Returns the tracking URI.

    With a SQLite file, artifacts (weights, pictures) go to artifacts/ beside it: MLflow's own default is
    a folder of the current directory, which would split one store over several places.
    """
    uri = cfg.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI
    mlflow.set_tracking_uri(uri)
    if uri.startswith(SQLITE):
        folder = Path(uri.removeprefix(SQLITE)).resolve().parent
        _make_folder(folder)
        with _one_at_a_time(folder / "connect.lock"):
            if mlflow.get_experiment_by_name(cfg.experiment) is None:
                mlflow.create_experiment(cfg.experiment, (folder / "artifacts" / cfg.experiment).as_uri())
    mlflow.set_experiment(cfg.experiment)
    return uri


def _make_folder(folder: Path) -> None:
    """Create the store's folder with a .gitignore that hides all of it. A folder that exists is left as it is."""
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".gitignore").write_text("*\n")


@contextmanager
def _one_at_a_time(lock: Path) -> Iterator[None]:
    """Let one process at a time through; the system frees the lock if its holder dies. No lock on Windows.

    MLflow (3.19) builds a new SQLite store without one: of four runs started together on a new store,
    three crashed on half-made tables.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return
    with open(lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def flat_params(cfg: Config) -> dict[str, object]:
    """The config as MLflow parameters: {"train.lr": 0.002, ...}."""
    return {f"{section}.{key}": value for section, values in dataclasses.asdict(cfg).items()
            for key, value in values.items()}


@contextmanager
def recorded_run(cfg: Config, net: torch.nn.Module) -> Iterator[mlflow.ActiveRun]:
    """An MLflow run around the training: the config and the machine first, wall time and peak RAM last.

    MLflow itself records the git commit, and marks the run FAILED if the body raises or is interrupted.
    """
    uri = connect(cfg.mlflow)
    start = time.perf_counter()
    with mlflow.start_run(run_name=cfg.run_name) as run:
        print(f"MLflow run {cfg.run_name} ({run.info.run_id}) in {uri}", flush=True)
        mlflow.log_params(flat_params(cfg) | {"model.parameters": sum(p.numel() for p in net.parameters())})
        mlflow.set_tags({"cpu": _cpu_name(), "cpu_count": os.cpu_count(), "torch": torch.__version__,
                         "python": platform.python_version()})
        yield run
        mlflow.log_metrics({"cost/minutes": (time.perf_counter() - start) / 60} | _peak_ram())


def _cpu_name() -> str:
    """The CPU's model name on Linux; elsewhere what Python knows, often only the architecture."""
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def _peak_ram() -> dict[str, float]:
    """The peak resident memory of this process so far, as a metric in GiB. Empty on Windows, which cannot tell."""
    try:
        import resource
    except ImportError:
        return {}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"cost/peak_ram_gb": peak / 2**30 if sys.platform == "darwin" else peak / 2**20}      # bytes; Linux: KiB
