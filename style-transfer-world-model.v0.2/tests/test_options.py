"""Entity settings: the config sections, the command-line options and their checks."""

import argparse

import pytest
from conftest import ROOT

from stwm.config import EntityCfg, load_config
from stwm.options import add_entity_args, describe, entity_options


def test_config_sections():
    cfg = load_config(ROOT / "configs" / "stwm.toml", ["entity.entities=12", "affinity.hidden=48"])
    assert cfg.entity.entities == 12 and cfg.entity.style_entities == 8 and cfg.affinity.hidden == 48
    assert cfg.transfer.style_size == 512 and cfg.decoder.steps > 0          # the shared sections are still there
    smoke = load_config(ROOT / "configs" / "smoke.toml")
    assert smoke.entity.window == 4 and smoke.affinity.steps == 6
    with pytest.raises(Exception):
        load_config(ROOT / "configs" / "stwm.toml", ["entity.no_such=1"])


def parse(*argv: str) -> dict:
    p = argparse.ArgumentParser()
    add_entity_args(p)
    return entity_options(p.parse_args(argv), p)


def test_options_and_checks():
    assert parse() == {}                                                     # nothing given: the config decides
    assert parse("--entities", "4", "--no-flow-links", "--colour-mode", "entity") == \
        {"entities": 4, "flow_links": False, "colour_mode": "entity"}
    for bad in (["--temporal", "1"], ["--max-gain", "0.5"], ["--window", "4", "--overlap", "4"], ["--entities", "-1"]):
        with pytest.raises(SystemExit):
            parse(*bad)


def test_describe():
    assert "v0.1" in describe(EntityCfg(entities=1, style_entities=1))
    line = describe(EntityCfg(entities=0, cov_blend=0.0, max_gain=1.5))
    assert line.startswith("auto clip x 8 painting entities") and "full maps" in line and "max gain 1.5" in line
