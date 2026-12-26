"""Shared fixtures: small tables of worlds, one bank and one plan. Nothing is downloaded or read."""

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
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def worlds():
    from wtm.worlds import make_worlds

    return make_worlds(6, 0)


@pytest.fixture(scope="session")
def transfers(worlds):
    """16 scenes to transfer between the 6 worlds, with their banks."""
    from wtm.evaluate import transfer_set

    return transfer_set(worlds, 16, 3, 0)
