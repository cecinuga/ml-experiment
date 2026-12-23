"""Shared fixtures: one smoke run (a few steps on tiny scenes), recorded in a throwaway MLflow store."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "utils"))

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"         # tests never reach the network
os.environ.pop("MLFLOW_TRACKING_URI", None)             # nor a server that this machine is set up for

# as the training config does: beside other work, threads that wait for a core made this suite several times slower
torch.set_num_threads(1)


def store_overrides(tmp: Path) -> list[str]:
    """Send every file a run writes into tmp."""
    return [f"mlflow.tracking_uri=sqlite:///{tmp / 'store' / 'mlflow.db'}", f"run.ckpt_dir={tmp / 'checkpoints'}"]


@pytest.fixture(scope="session")
def smoke(tmp_path_factory):
    """(tmp folder, config, checkpoint) of the smoke config, trained once."""
    from sfunet.config import load_config
    from sfunet.training import train

    tmp = tmp_path_factory.mktemp("smoke")
    cfg = load_config(ROOT / "configs" / "smoke.toml", store_overrides(tmp))
    return tmp, cfg, train(cfg)
