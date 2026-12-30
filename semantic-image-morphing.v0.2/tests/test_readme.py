"""The tables of the README describe the network and the settings that are in the code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from graft.config import Config
from graft.features import Features
from graft.painter import Painter

ROOT = Path(__file__).resolve().parents[1]


def readme_rows() -> list[list[str]]:
    lines = (ROOT / "README.md").read_text("utf-8").splitlines()
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]


def number(text: str) -> float:
    return float(text.replace(",", "").replace("*", ""))


def weights(module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_readme_counts_the_weights_of_every_part():
    painter, found = Painter(), 0
    names = dict(painter.named_children())
    for cells in readme_rows():
        parts = re.findall(r"`(\w+)`", cells[0])
        if parts and all(p in names for p in parts):
            assert number(cells[-1]) == sum(weights(names[p]) for p in parts), cells[0]
            found += 1
        elif cells[0] == "**painter, all**":
            assert number(cells[-1]) == weights(painter)
            found += 1
        elif cells[0] == "`Features`":
            layers = Features(pretrained=False).layers
            assert number(cells[-1]) == sum(weights(layer) for layer in layers[:23])        # 22 = relu4_3
            found += 1
    assert found == 7


def test_readme_names_the_settings_of_the_code():
    cfg, found = Config(), 0
    for cells in readme_rows():
        if match := re.fullmatch(r"`(data|model|loss|train)\.(\w+)`", cells[0]):
            assert number(cells[1]) == pytest.approx(float(getattr(getattr(cfg, match[1]), match[2]))), cells[0]
            found += 1
    assert found >= 14
