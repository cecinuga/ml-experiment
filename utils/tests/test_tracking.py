"""Run's promises about MLflow: names it refuses, non-finite values, failures and resuming."""

import pytest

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
