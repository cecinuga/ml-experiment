"""Run's promises about MLflow: names it refuses, non-finite values, failures and resuming."""

from datetime import datetime
from types import SimpleNamespace

import pytest

from stwm_utils import tracking
from stwm_utils.testing import recorded_runs
from stwm_utils.tracking import Run


def test_run_records_resumes_and_marks_failures(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    with Run(uri, name="a", experiment="t", config={"train": {"lr": 0.1}}, system_metrics=False) as run:
        run.log({"stwm@0.6/loss": 2.0, "bad": float("nan")}, step=3)   # "@" is not allowed in MLflow keys
    with pytest.raises(RuntimeError), Run(uri, experiment="t", config={"train": {"lr": 0.5}},
                                          run_id=run.id, system_metrics=False) as again:
        again.log({"stwm@0.6/loss": 1.0}, step=4)
        raise RuntimeError("boom")
    [saved] = recorded_runs(uri)
    assert saved.info.run_id == run.id == again.id and saved.info.status == "FAILED"
    assert saved.data.metrics == {"stwm_0.6/loss": 1.0}
    assert saved.data.params == {"train.lr": "0.1"}                    # a resumed run keeps its parameters
    logs = "".join(p.read_text() for p in (tmp_path / "artifacts").rglob("events/*.log"))
    assert "Non-finite" in logs and "boom" in logs


def test_unknown_run_id_starts_a_new_run(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    with Run(uri, experiment="t", run_id="20260101-000000-decoder", system_metrics=False) as run:
        pass
    assert [r.info.run_id for r in recorded_runs(uri)] == [run.id]


def test_total_steps_adds_progress_speed_and_finish_time(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    clock = {"s": 0.0}                                                 # seconds since the run started
    start = datetime(2026, 1, 1, 12).timestamp()
    monkeypatch.setattr(tracking, "time", SimpleNamespace(
        monotonic=lambda: clock["s"], time=lambda: start + clock["s"], time_ns=lambda: 0,
        strftime=tracking.time.strftime, localtime=tracking.time.localtime))
    with Run(uri, name="timed", experiment="t", system_metrics=False) as run:
        for step, seconds in ((0, 100), (10, 700), (20, 2500)):        # step 0 is a slow warm-up: not in the pace
            clock["s"] = seconds
            run.log({"loss": 1.0}, step, total_steps=41)
            [now] = recorded_runs(uri)
            assert now.data.tags["steps"] == f"{step + 1}/41"          # there from the first one
            assert ("estimated_finish" in now.data.tags) == (step > 0)
    with Run(uri, name="plain", experiment="t", system_metrics=False) as run:
        run.log({"loss": 1.0}, 0)
        run.log({"loss": 1.0}, 10)
    saved = {r.info.run_name: r.data for r in recorded_runs(uri)}
    assert saved["timed"].metrics == {"loss": 1.0, "speed/steps_per_s": pytest.approx(10 / 1800)}   # the last interval
    # 20 steps left at the average pace, 20 steps in 2400 s: 2400 s after 12:41:40
    assert saved["timed"].tags["estimated_finish"].startswith("2026-01-01 13:21 ")
    assert saved["plain"].metrics == {"loss": 1.0} and not {"steps", "estimated_finish"} & set(saved["plain"].tags)
