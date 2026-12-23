"""The shared training stages on synthetic data in a few seconds: decoder, dynamics and the JEPA fallback."""

from pathlib import Path

from stwm_utils.config import load_config
from stwm_utils.testing import recorded_runs
from stwm_utils.training import train_decoder, train_dynamics, train_jepa

SMOKE = Path(__file__).with_name("smoke.toml")


def smoke_cfg(tmp_path, **extra):
    over = [f"run.tracking_uri=sqlite:///{tmp_path / 'runs' / 'mlflow.db'}", f"run.ckpt_dir={tmp_path / 'ck'}", f"data.cache_dir={tmp_path / 'cache'}",
            "decoder.steps=6", "decoder.eval_every=3", "decoder.sample_every=3", "decoder.ckpt_every=3",
            "dynamics.steps=4", "jepa.steps=4", "jepa.eval_every=2", "dynamics.eval_every=2"]
    over += [f"{k}={v}" for k, v in extra.items()]
    return load_config(SMOKE, over)


def test_decoder_stage_logs_a_finished_run(tmp_path):
    best = train_decoder(smoke_cfg(tmp_path))
    assert best.exists() and (tmp_path / "ck" / "decoder.pt").exists()
    [run] = recorded_runs(f"sqlite:///{tmp_path / 'runs' / 'mlflow.db'}")
    assert run.info.status == "FINISHED" and run.data.metrics["decoder/loss"] > 0
    assert run.data.params["decoder.steps"] == "6"
    gates = [v for k, v in run.data.tags.items() if k.startswith("gate.")]
    assert gates and all(v.startswith(("pass", "fail")) for v in gates)
    assert "model.D decoder" in run.data.tags


def test_dynamics_and_jepa_stages_run(tmp_path):
    cfg = smoke_cfg(tmp_path)
    assert train_dynamics(cfg).exists()
    out = train_jepa(cfg)
    assert out.exists()
    # the trained JEPA encoder plugs into the decoder stage
    cfg = smoke_cfg(tmp_path, **{"encoder.kind": "jepa", "encoder.checkpoint": str(out), "decoder.widths": "[256, 64, 32, 16]"})
    assert train_decoder(cfg).exists()
