"""Shared fixtures: toy streets, and one thread so that runs repeat bit by bit and leave the cores alone."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def toy_pack(tmp_path_factory):
    from worldswap.synthetic import toy_streets

    return toy_streets(tmp_path_factory.mktemp("toy"), 12, seed=0)
