"""The whole STWM path on synthetic data in a few seconds: train D briefly, then stylise."""

import json
from pathlib import Path

import numpy as np

from stwm.config import load_config
from stwm.pipeline import STWM
from stwm.train import train_decoder, train_dynamics, train_jepa

ROOT = Path(__file__).resolve().parents[1]  # configs/ is read relative to the project folder


def smoke_cfg(tmp_path, **extra):
    over = [f"run.logdir={tmp_path / 'runs'}", f"run.ckpt_dir={tmp_path / 'ck'}", f"data.cache_dir={tmp_path / 'cache'}",
            "decoder.steps=6", "decoder.eval_every=3", "decoder.sample_every=3", "decoder.ckpt_every=3",
            "dynamics.steps=4", "jepa.steps=4", "jepa.eval_every=2", "dynamics.eval_every=2"]
    over += [f"{k}={v}" for k, v in extra.items()]
    return load_config("configs/smoke.toml", over)


def test_decoder_stage_then_stylize(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = smoke_cfg(tmp_path)
    best = train_decoder(cfg)
    assert best.exists() and (tmp_path / "ck" / "decoder.pt").exists()
    run_dir = next((tmp_path / "runs").iterdir())
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["status"] == "done"
    assert {g["status"] for g in meta["gates"]} <= {"pass", "fail"}
    assert any(m["name"] == "D decoder" and m["trainable_params"] > 0 for m in meta["models"])
    assert (run_dir / "media").iterdir()

    model = STWM.from_checkpoint(best)
    rng = np.random.default_rng(0)
    frames = (rng.random((5, 70, 90, 3)) * 255).astype(np.uint8)
    style = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    res = model.stylize(frames, style, alpha=0.7)
    assert res.frames.shape == (5, 64, 88, 3) and res.frames.dtype == np.uint8  # cropped to multiples of 8

    # resuming continues the same dashboard run
    cfg2 = smoke_cfg(tmp_path, **{"decoder.steps": 9})
    train_decoder(cfg2, resume=str(best.parent / "last.pt"))
    assert len(list((tmp_path / "runs").iterdir())) == 1


def test_dynamics_and_jepa_stages_run(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = smoke_cfg(tmp_path)
    assert train_dynamics(cfg).exists()
    out = train_jepa(cfg)
    assert out.exists()
    # the trained JEPA encoder plugs into the decoder stage
    cfg = smoke_cfg(tmp_path, **{"encoder.kind": "jepa", "encoder.checkpoint": str(out), "decoder.widths": "[256, 64, 32, 16]"})
    assert train_decoder(cfg).exists()
