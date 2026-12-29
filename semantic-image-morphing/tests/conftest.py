"""Shared fixtures: a folder of drawn cars and dogs, and a small network. Nothing is downloaded, no photo is read."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "utils"))

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"         # tests never reach the network
os.environ.pop("MLFLOW_TRACKING_URI", None)             # nor a server that this machine is set up for
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def drawn(tmp_path_factory) -> Path:
    """A dataset of drawn pictures of 64 x 64: 32 of each domain to train on, 8 in val, 8 in test."""
    from morphing.data import draw_dataset

    root = tmp_path_factory.mktemp("drawn")
    draw_dataset(root)
    return root


@pytest.fixture
def net():
    """A small untrained network in eval mode."""
    from morphing.model import BetaVAE

    torch.manual_seed(0)
    return BetaVAE(32, 6, 4).eval()
