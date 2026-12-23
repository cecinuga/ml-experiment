"""The training run and what it leaves in MLflow."""

from __future__ import annotations

import json
import subprocess
import sys

import mlflow
import pytest
import torch
from conftest import ROOT, store_overrides
from mlflow import MlflowClient

from sfunet.config import load_config
from sfunet.scenes import DOMAINS, SOURCE
from sfunet.tracking import connect, recorded_run
from sfunet.training import FINAL_SEED, load_checkpoint, score_domain, train

SMOKE = ROOT / "configs" / "smoke.toml"


def client_and_run(cfg):
    client = MlflowClient(cfg.mlflow.tracking_uri)
    experiment = client.get_experiment_by_name(cfg.mlflow.experiment)
    return client, client.search_runs([experiment.experiment_id])[0]


def test_run_is_recorded(smoke):
    tmp, cfg, path = smoke
    client, run = client_and_run(cfg)
    assert run.info.status == "FINISHED" and run.info.run_name == "smoke"
    assert run.data.params["train.lr"] == "0.002" and run.data.params["model.widths"] == "[8, 8, 16, 16]"
    assert {"cpu", "torch"} <= run.data.tags.keys()
    metrics = run.data.metrics
    assert {"train/loss", "train/lr", "train/grad_norm", "train/labels_class", "train/agree_js", "val/pq_aware",
            "final/unseen_mean/pq_aware", "cost/minutes", "cost/peak_ram_gb"} <= metrics.keys()
    assert {f"final/{d}/pq_agnostic" for d in DOMAINS} <= metrics.keys()
    assert [m.step for m in client.get_metric_history(run.info.run_id, "train/loss")] == [0, 2, 4, 5]
    assert [m.step for m in client.get_metric_history(run.info.run_id, "val/pq_aware")] == [3, 6]
    files = {f.path for folder in ("", "checkpoint", "images") for f in client.list_artifacts(run.info.run_id, folder)}
    assert {"results.json", f"checkpoint/{path.name}"} <= files
    assert sum(f.startswith("images/final_") and f.endswith(".png") for f in files) == len(DOMAINS)
    assert (tmp / "store" / "artifacts").is_dir() and (tmp / "store" / ".gitignore").read_text() == "*\n"


def test_checkpoint_gives_the_recorded_score(smoke):
    _, cfg, path = smoke
    net, threshold = load_checkpoint(path)
    client, run = client_and_run(cfg)
    scores, _ = score_domain(net, SOURCE, cfg.eval.images, FINAL_SEED)
    assert scores[threshold] == tuple(run.data.metrics[f"final/source/pq_{kind}"] for kind in ("aware", "agnostic"))
    results = json.loads(mlflow.artifacts.load_text(run.info.artifact_uri + "/results.json"))
    assert results["threshold"] == threshold


def test_recording_does_not_touch_the_training(smoke, tmp_path):
    """The same run with other logging and evaluation intervals ends with the same weights, bit for bit."""
    _, _, path = smoke
    other = train(load_config(SMOKE, store_overrides(tmp_path) + ["mlflow.log_every=1", "eval.every=2"]))
    a, b = (torch.load(p, weights_only=True)["state"] for p in (path, other))
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("override", ["model.kind=plain", "model.aspp=true", "data.style_aug=false",
                                      "data.unknown=true"])
def test_every_variant_trains(tmp_path, override):
    cfg = load_config(SMOKE, store_overrides(tmp_path) + [override, "train.steps=2", "eval.images=2"])
    net, _ = load_checkpoint(train(cfg))
    assert net.seg.out_channels == 3 + cfg.data.unknown
    _, run = client_and_run(cfg)
    assert ("train/agree_js" in run.data.metrics) == (cfg.model.kind == "sf")


def test_a_crash_is_recorded_as_failed(tmp_path):
    cfg = load_config(SMOKE, store_overrides(tmp_path))
    with pytest.raises(RuntimeError, match="boom"), recorded_run(cfg, torch.nn.Conv2d(1, 1, 1)):
        raise RuntimeError("boom")
    assert client_and_run(cfg)[1].info.status == "FAILED"


def test_tracking_uri_comes_from_the_config_then_the_environment(tmp_path, monkeypatch):
    env, conf = (f"sqlite:///{tmp_path / name / 'mlflow.db'}" for name in ("env", "conf"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", env)
    assert connect(load_config(SMOKE).mlflow) == env and (tmp_path / "env" / "mlflow.db").exists()
    assert connect(load_config(SMOKE, [f"mlflow.tracking_uri={conf}"]).mlflow) == conf


def test_runs_can_start_together_on_a_new_store(tmp_path):
    """Without the lock, all but one or two of these crashed while MLflow was making its tables."""
    code = ("import sys; from sfunet.config import MlflowCfg; from sfunet.tracking import connect; "
            "connect(MlflowCfg(tracking_uri=sys.argv[1]))")
    uri = f"sqlite:///{tmp_path / 'new' / 'mlflow.db'}"
    runs = [subprocess.Popen([sys.executable, "-c", code, uri], cwd=ROOT, stderr=subprocess.PIPE, text=True)
            for _ in range(4)]
    errors = [r.communicate()[1] for r in runs]
    assert [r.returncode for r in runs] == [0] * 4, errors


def test_an_existing_folder_is_not_given_a_gitignore(tmp_path):
    connect(load_config(SMOKE, [f"mlflow.tracking_uri=sqlite:///{tmp_path / 'mlflow.db'}"]).mlflow)
    assert not (tmp_path / ".gitignore").exists()


@pytest.mark.parametrize("override", ["model.kind=yolo", "model.widths=[8,8]", "train.steps=0", "mlflow.log_every=0"])
def test_bad_values_are_refused(override):
    with pytest.raises(ValueError, match=override.split("=")[0]):
        load_config(SMOKE, [override])


def test_script_help_and_run(tmp_path):
    script = [sys.executable, "scripts/train.py"]
    text = subprocess.run([*script, "--help"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert "examples:" in text and "Default:" in text
    sets = [a for o in store_overrides(tmp_path) + ["train.steps=2", "eval.images=2"] for a in ("--set", o)]
    r = subprocess.run([*script, "--config", "configs/smoke.toml", *sets], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "checkpoint: " in r.stdout and list((tmp_path / "checkpoints").glob("smoke-*.pt"))
