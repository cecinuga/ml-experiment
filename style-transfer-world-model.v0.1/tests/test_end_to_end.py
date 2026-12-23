"""The whole STWM path on synthetic data in a few seconds: train D briefly, then stylise.
(The dynamics and JEPA stages are tested with the shared code, in ../utils/tests.)"""

from pathlib import Path

import numpy as np

from stwm.pipeline import STWM
from stwm_utils.config import load_config
from stwm_utils.training import train_decoder
from stwm_utils.testing import recorded_runs

ROOT = Path(__file__).resolve().parents[1]  # configs/ is read relative to the project folder


def smoke_cfg(tmp_path, **extra):
    over = [f"run.tracking_uri=sqlite:///{tmp_path / 'runs' / 'mlflow.db'}", f"run.ckpt_dir={tmp_path / 'ck'}", f"data.cache_dir={tmp_path / 'cache'}",
            "decoder.steps=6", "decoder.eval_every=3", "decoder.sample_every=3", "decoder.ckpt_every=3",
            "dynamics.steps=4", "jepa.steps=4", "jepa.eval_every=2", "dynamics.eval_every=2"]
    over += [f"{k}={v}" for k, v in extra.items()]
    return load_config("configs/smoke.toml", over)


def test_decoder_stage_then_stylize(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = smoke_cfg(tmp_path)
    best = train_decoder(cfg)
    assert best.exists() and (tmp_path / "ck" / "decoder.pt").exists()
    store = f"sqlite:///{tmp_path / 'runs' / 'mlflow.db'}"
    [run] = recorded_runs(store)
    assert run.info.status == "FINISHED"
    gates = [v for k, v in run.data.tags.items() if k.startswith("gate.")]
    assert gates and all(v.startswith(("pass", "fail")) for v in gates)
    assert "model.D decoder" in run.data.tags
    assert list((tmp_path / "runs" / "artifacts").rglob("*.png"))

    model = STWM.from_checkpoint(best)
    rng = np.random.default_rng(0)
    frames = (rng.random((5, 70, 90, 3)) * 255).astype(np.uint8)
    style = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    res = model.stylize(frames, style, alpha=0.7)
    assert res.frames.shape == (5, 64, 88, 3) and res.frames.dtype == np.uint8  # cropped to multiples of 8

    # resuming continues the same MLflow run
    cfg2 = smoke_cfg(tmp_path, **{"decoder.steps": 9})
    train_decoder(cfg2, resume=str(best.parent / "last.pt"))
    assert [r.info.run_id for r in recorded_runs(store)] == [run.info.run_id]
