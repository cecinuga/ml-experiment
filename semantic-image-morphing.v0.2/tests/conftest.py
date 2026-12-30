"""Shared fixtures: drawn photos, a VGG16 with random weights and a small painter. Nothing is downloaded."""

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
def features():
    from graft.features import Features

    torch.manual_seed(0)
    return Features(pretrained=False)


@pytest.fixture
def painter():
    from graft.painter import Painter

    torch.manual_seed(0)
    return Painter(16, 1).eval()


@pytest.fixture
def photos() -> torch.Tensor:
    """Two different textures, (2, 3, 64, 64) in [0, 1]."""
    from stwm_utils.data import to_tensor
    from stwm_utils.testing import texture

    return to_tensor([texture(64, 64, seed) for seed in (1, 2)])
