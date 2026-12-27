"""MLflow side of a training or evaluation run.

The stages describe themselves through `Run` (metrics, stages, models, gates, events, pictures) and this
module decides where each of those lands in MLflow. Design rules:

* No server and no setup: without a tracking URI, runs go to one SQLite file at the repository's root,
  `../mlruns/mlflow.db`, which `mlflow ui` can show while they train.
* `run.tracking_uri` wins, then the standard MLFLOW_TRACKING_URI, so no address is written in a config.
* Numbers are buffered and written every few seconds: a database commit per step would cost more than it tells.
* Recording never touches the training: it draws no random number.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

# MLflow reports anonymous usage statistics unless told not to, and a training run has no reason to call home.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
from mlflow.entities import Metric  # noqa: E402

SQLITE = "sqlite:///"
DEFAULT_URI = SQLITE + "../mlruns/mlflow.db"   # relative to the version folder, as every path in a config
FLUSH_SECONDS = 5.0
TAG_CHARS = 5000                               # MLflow refuses longer tag values; the full text is an artifact


def connect(uri: str, experiment: str) -> str:
    """Point MLflow at the store (`uri`, else MLFLOW_TRACKING_URI, else the repository's file) and select the
    experiment, creating both if needed. Returns the URI used.

    With a SQLite file, artifacts go to artifacts/ beside it: MLflow's own default is a folder of the current
    directory, which would split one store over several places.
    """
    uri = uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI
    mlflow.set_tracking_uri(uri)
    if uri.startswith(SQLITE):
        folder = Path(uri.removeprefix(SQLITE)).resolve().parent
        if not folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
            (folder / ".gitignore").write_text("*\n")
        with _one_at_a_time(folder / "connect.lock"):
            if mlflow.get_experiment_by_name(experiment) is None:
                mlflow.create_experiment(experiment, (folder / "artifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)
    return uri


@contextmanager
def _one_at_a_time(lock: Path) -> Iterator[None]:
    """Let one process at a time create the store: MLflow 3.19 builds a new SQLite store without a lock, and
    runs started together crash on half-made tables. No lock on Windows."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    with open(lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _key(name: str) -> str:
    """A name MLflow accepts for a metric, tag or image ("stwm@0.6" has a character it refuses)."""
    return re.sub(r"[^\w\-. /:]", "_", name)


def _flat(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested config dicts as MLflow parameters: {"decoder.lr": 0.001, ...}."""
    out: dict[str, Any] = {}
    for k, v in values.items():
        if isinstance(v, Mapping):
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out[_key(f"{prefix}{k}")] = v
    return out


class Run:
    """One MLflow run, open from construction until `finish` or the end of a `with` block.

    Leaving the block through an exception marks the run FAILED (with the traceback in MLflow's status),
    Ctrl+C marks it KILLED. `run_id` continues an earlier run; an id the store does not know (a checkpoint
    from another machine) starts a new run and says so. `id` is the MLflow run id.

    Where things land: config -> parameters; `log` -> metrics, and the tags `steps` and `estimated_finish`;
    `log_image` -> images; `note` -> the run's description; `set_gate`, `add_model`, `start_stage` -> tags; `event` ->
    events/*.log; metric definitions -> metrics.json.
    """

    def __init__(self, tracking_uri: str = "", name: str = "run", experiment: str = "stwm",
                 config: Mapping[str, Any] | None = None, description: str = "", tags: list[str] | None = None,
                 run_id: str | None = None, system_metrics: bool = True) -> None:
        uri = connect(tracking_uri, experiment)
        known = bool(run_id) and _exists(run_id)
        self._run = mlflow.start_run(run_id=run_id if known else None, run_name=None if known else name,
                                     log_system_metrics=system_metrics)
        self.id = self._run.info.run_id
        self._client = mlflow.MlflowClient()
        self._buffer: list[Metric] = []
        self._events: list[str] = []
        self._events_file = f"events/{time.time_ns()}.log"      # one per session, so resuming keeps the old ones
        self._definitions: dict[str, dict[str, Any]] = {}
        self._notes = [description] if description else []
        self._stage = ""
        self._step = 0
        self._first_lap: tuple[int, float] | None = None        # (step, monotonic seconds) of the first timed `log`
        self._last_lap = (0, 0.0)                               # ... and of the latest one
        self._progress: dict[str, str] = {}                     # tags that the next flush writes
        self._flushed = time.monotonic()
        self._closed = False
        if not known:                                           # MLflow refuses to change a parameter
            mlflow.log_params({k: str(v)[:TAG_CHARS] for k, v in _flat(config or {}).items()})
            mlflow.set_tags({"kind": " ".join(tags or []), "folder": Path.cwd().name,
                             "python": platform.python_version()})
            self._describe()
        if run_id:
            self.event("Run resumed." if known else f"Run {run_id} is not in {uri}: started a new run.")
        print(f"MLflow run {name} ({self.id}) in {uri}", flush=True)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, kind, exc, _tb) -> None:
        if kind is None:
            self.finish("FINISHED")
        elif issubclass(kind, KeyboardInterrupt):
            self.finish("KILLED")
        else:
            self.event(f"{kind.__name__}: {exc}")
            self.finish("FAILED")

    def define_metric(self, name: str, title: str, description: str = "", **info: Any) -> None:
        """Say what a metric means (goal, unit, group, target...): saved as metrics.json in the run."""
        self._definitions[_key(name)] = {"title": title, "description": description, **info}

    def start_stage(self, name: str, total_steps: int | None = None) -> None:
        """Name the stage now running, as the tag `stage`."""
        self._stage = name
        mlflow.set_tag("stage", name)
        self.event(f"Stage '{name}' started" + (f", {total_steps} steps." if total_steps else "."))

    def end_stage(self, name: str) -> None:
        self.event(f"Stage '{name}' done.")
        self.flush()

    def add_model(self, name: str, params: Any, trainable: bool = True, source: str = "",
                  description: str = "", role: str = "") -> None:
        """Record a module as the tag `model.<name>`. params: a torch module (its parameters are counted) or
        a count."""
        if hasattr(params, "parameters"):
            sizes = [(p.numel(), p.requires_grad) for p in params.parameters()]
            params, learning = sum(n for n, _ in sizes), sum(n for n, grad in sizes if grad)
        else:
            learning = params
        text = f"{params} parameters, {learning if trainable else 0} trainable. {role}. {source}. {description}"
        mlflow.set_tag(_key(f"model.{name}"), text[:TAG_CHARS])

    def note(self, title: str, body: str) -> None:
        """A paragraph of the run's description (what the run is, how to read it)."""
        self._notes.append(f"### {title}\n\n{body}")
        self._describe()

    def set_gate(self, name: str, status: str, value: Any = None, threshold: str = "",
                 description: str = "") -> None:
        """A pass/fail check of the experiment, as the tag `gate.<name>`."""
        if status not in {"pass", "fail", "pending", "warn"}:
            raise ValueError(f"unknown gate status {status!r}")
        measured = "" if value is None else f" {value}"
        mlflow.set_tag(_key(f"gate.{name}"), f"{status}{measured} (needs {threshold}). {description}"[:TAG_CHARS])

    def log(self, values: Mapping[str, float], step: int | None = None, total_steps: int | None = None) -> None:
        """Buffer scalar values at a step (default: the last step seen). NaN and inf are reported as events.

        total_steps: how many steps the run will do, counted from 0. When given, the tag `steps` ("51/3000": done,
        total) is recorded too and, from the second such call on, the metric `speed/steps_per_s` and the tag
        `estimated_finish`; the step must grow between the calls.
        """
        self._step = self._step if step is None else int(step)
        if total_steps is not None:
            values = {**values, **self._pace(total_steps)}
        now = int(time.time() * 1000)
        bad = [k for k, v in values.items() if not math.isfinite(v)]
        self._buffer += [Metric(_key(k), float(v), now, self._step) for k, v in values.items() if k not in bad]
        if bad:
            self.event(f"Non-finite value (NaN or inf) for {', '.join(bad)} at step {self._step}.")
        if time.monotonic() - self._flushed > FLUSH_SECONDS:
            self.flush()

    def _pace(self, total_steps: int) -> dict[str, float]:
        """Steps per second since the previous call. The steps done and the finish time wait for the next flush.

        The first call only starts the clock: the first step is a slow warm-up. The estimate takes the average pace
        since then, which one slow interval moves little. Evaluations between two calls count, since they delay the
        finish too.
        """
        self._progress["steps"] = f"{self._step + 1}/{total_steps}"
        now = time.monotonic()
        if self._first_lap is None:
            self._first_lap = self._last_lap = (self._step, now)
            return {}
        (first_step, began), (last_step, lapped) = self._first_lap, self._last_lap
        self._last_lap = (self._step, now)
        left_s = (total_steps - 1 - self._step) * (now - began) / (self._step - first_step)
        # with its time zone: MLflow's page shows its own times in the browser's, which may be another one
        finish = time.localtime(time.time() + left_s)
        self._progress["estimated_finish"] = time.strftime("%Y-%m-%d %H:%M %Z", finish)
        return {"speed/steps_per_s": (self._step - last_step) / (now - lapped)}

    def log_image(self, tag: str, image: np.ndarray, step: int | None = None, caption: str = "") -> None:
        """Save an (H, W[, C]) image, uint8 or float in [0, 1]; images of one tag form a time line."""
        step = self._step if step is None else int(step)
        mlflow.log_image(np.asarray(image), key=_key(tag), step=step, synchronous=True)
        if caption:
            self.event(f"Picture '{tag}' at step {step}: {caption}")

    def event(self, msg: str) -> None:
        """A line of the run's log."""
        self._events.append(f"{time.strftime('%H:%M:%S')} [{self._stage}] {msg}")

    def flush(self) -> None:
        for i in range(0, len(self._buffer), 1000):             # the largest batch MLflow accepts
            self._client.log_batch(self.id, metrics=self._buffer[i:i + 1000])
        self._buffer, self._flushed = [], time.monotonic()
        if self._progress:
            mlflow.set_tags(self._progress)
            self._progress = {}
        if self._events:
            mlflow.log_text("\n".join(self._events) + "\n", self._events_file)
        if self._definitions:
            mlflow.log_text(json.dumps(self._definitions, indent=1), "metrics.json")

    def finish(self, status: str = "FINISHED") -> None:
        """Write what is buffered and close the run. Calling it again does nothing."""
        if self._closed:
            return
        self.flush()
        mlflow.end_run(status)
        self._closed = True

    def _describe(self) -> None:
        if self._notes:
            mlflow.set_tag("mlflow.note.content", "\n\n".join(self._notes)[:TAG_CHARS])


def _exists(run_id: str) -> bool:
    try:
        mlflow.get_run(run_id)
    except mlflow.exceptions.MlflowException:
        return False
    return True
