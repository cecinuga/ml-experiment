"""The tables of the README describe the network and the settings that are in the code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from morphing.config import Config
from morphing.model import BetaVAE

ROOT = Path(__file__).resolve().parents[1]


def numbers(text: str) -> int:
    return int(text.replace(",", "").replace("*", ""))


def readme_rows() -> list[list[str]]:
    lines = (ROOT / "README.md").read_text("utf-8").splitlines()
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if line.startswith("|")]


def test_readme_counts_the_weights_of_every_part():
    net, found = BetaVAE(), 0
    for cells in readme_rows():
        if match := re.fullmatch(r"`((?:encoder|decoder)[\w.]*)`", cells[0]):
            part = net.get_submodule(match[1])
            assert numbers(cells[-1]) == sum(p.numel() for p in part.parameters()), match[1]
            found += 1
        elif cells[0] == "**all**":
            assert numbers(cells[-1]) == sum(p.numel() for p in net.parameters())
            found += 1
    assert found == 7


def test_readme_names_the_settings_of_the_code():
    cfg, found = Config(), 0
    for cells in readme_rows():
        if match := re.fullmatch(r"`(data|model|loss|train)\.(\w+)`", cells[0]):
            value = getattr(getattr(cfg, match[1]), match[2])
            assert float(cells[1].replace(",", "")) == pytest.approx(float(value)), cells[0]
            found += 1
    assert found >= 12
