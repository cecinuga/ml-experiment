# SF-InstUNet v0.1: usage guide

How to install, train, and follow a run in MLflow. For what the model is and why, read the
[README](../README.md) first. Run every command from this folder
(`domain-generalizable-segmentation.v0.1/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [MLflow](#mlflow) ·
[Training](#training-trainpy) · [Reproducing the results](#reproducing-the-results) ·
[Using a checkpoint](#using-a-checkpoint) · [Tests](#tests) · [Layout](#layout)

## Quick start

```bash
cd domain-generalizable-segmentation.v0.1
uv sync --extra dev                                              # PyTorch (CPU wheels), SciPy, MLflow, pytest
uv run scripts/train.py --config configs/smoke.toml              # a few seconds: does everything run?

uv run scripts/train.py --set run.threads=0                      # SF-InstUNet, about 6 minutes on 4 cores
uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db       # in a second terminal: watch it live
```

Open http://localhost:5000, choose **Model training** at the top left, then the experiment
`domain-generalizable-segmentation.v0.1`. There is no dataset to download: the scenes are drawn.
For real photos, which the code cannot read yet, see the [dataset guide](dataset.md).

## Setup

The shared code in [`../utils`](../../utils) (`stwm_utils`) is installed as an editable package. The
training runs on the CPU.

MLflow sends anonymous usage statistics to its developers unless `MLFLOW_DISABLE_TELEMETRY=true` is set.
The tests set it.

## MLflow

**Where runs go.** The first of these that is set:

1. `mlflow.tracking_uri` in the config, or `--set mlflow.tracking_uri=...`;
2. the environment variable `MLFLOW_TRACKING_URI`;
3. nothing set: the SQLite file `../mlruns/mlflow.db`, one store for the whole repository. Its artifacts
   are beside it, in `../mlruns/artifacts/`. The folder is created on the first run and ignores itself in
   git.

**On a server**, for example to follow runs from another machine:

```bash
uv run mlflow server --host 127.0.0.1 --port 5000                # where the server lives
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run scripts/train.py
```

The user, password or token of a remote server are read by MLflow itself from
`MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` and `MLFLOW_TRACKING_TOKEN`: keep them out of the
configs.

**What to look at.**

| In the UI | What it shows |
|---|---|
| runs table, chart view (second icon) | the curves of the selected runs on the same axes |
| a run, *Model metrics* | every curve; *Auto-refresh* keeps it live |
| a run, *Artifacts* | `images/` (pictures), `checkpoint/`, `results.json` |

What the published runs with augmentation look like, to compare yours with:

| Metric | What it does over the 800 steps |
|---|---|
| `train/loss` | about 8 at the first step, 3 after 100, 1.2 at the end |
| `train/labels_class`, `_distance`, `_centre`, `_offset` | all four fall, to between a tenth and a third of where they start. One that stays flat points at its head |
| `train/agree_js` | rises for the first 300 steps, as the answers become sure enough to disagree, then falls slowly |
| `train/agree_offset`, `_feature` | fall to about a fifth |
| `train/agree_centre`, `_whitening` | small and nearly flat |
| `train/grad_norm` | above 10 (the clip) in the first steps, then mostly 2 to 7, with a rare spike for the plain U-Net |
| `val/pq_aware`, `val/pq_agnostic` | rise together to about 0.84. Agnostic high and aware low would mean objects found but misnamed |
| `final/<domain>/...`, `final/unseen_mean/...` | logged once, at the end |

`train/agree_...` exists for SF-InstUNet only, and `train/ramp` is the share of their weight that these terms
have reached.

To find runs in the search box: ``metrics.`final/unseen_mean/pq_aware` > 0.4 and params.`model.kind` = "sf"``.
The same from Python:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///../mlruns/mlflow.db")
runs = mlflow.search_runs(experiment_names=["domain-generalizable-segmentation.v0.1"])
print(runs[["tags.mlflow.runName", "metrics.final/unseen_mean/pq_aware", "metrics.cost/minutes"]])
```

## Training: `train.py`

```bash
uv run scripts/train.py                                          # SF-InstUNet as published: one core, 14 minutes
uv run scripts/train.py --set model.kind=plain                   # the plain U-Net baseline
uv run scripts/train.py --set data.style_aug=false --set run.seed=1
uv run scripts/train.py --set train.steps=3000 --set run.threads=0       # one longer run on all cores
```

| Option | Default | What it does |
|---|---|---|
| `--config PATH` | `configs/scenes.toml` | the config; every key and its default is in `sfunet/config.py` |
| `--set KEY=VALUE` | | override one config value (repeatable) |

| Key | Default | What it does |
|---|---|---|
| `run.name` | `""` | MLflow name of the run; empty = `<model>-aug<0 or 1>-seed<n>` |
| `run.seed` | 0 | weights, scenes, styles and noise |
| `run.threads` | 1 | CPU threads; 0 = all cores, 2.5 times faster for a single run on 4 cores. The published runs used 1 |
| `run.ckpt_dir` | `checkpoints` | where the checkpoint is written, besides MLflow |
| `model.kind` | `sf` | `sf` = SF-InstUNet, `plain` = the plain U-Net with the same heads |
| `model.widths` | `[16, 32, 64, 128]` | channels of the four levels |
| `model.skip_drop` | 0.2 | how often a firewall drops an image's whole skip in training |
| `model.aspp` | false | dilated context at the bottleneck, for images much larger than 64 pixels |
| `data.batch` | 16 | scenes per step, two views each |
| `data.style_aug` | true | each view gets its own random style |
| `data.unknown` | false | paste random blobs as an "unknown object" class |
| `train.steps` | 800 | |
| `train.lr`, `train.weight_decay` | 2e-3, 1e-4 | AdamW; the learning rate is the peak of a one-cycle schedule |
| `train.grad_clip` | 10 | gradient norm clip |
| `train.ramp` | 0.2 | share of the steps over which the agreement terms reach their weight |
| `train.w_js`, `w_centre`, `w_offset`, `w_feature`, `w_whitening` | 1, 10, 0.1, 0.1, 0.1 | weights of the agreement terms |
| `eval.every` | 200 | steps between two scores on held-out source images |
| `eval.images` | 128 | images per score |
| `mlflow.tracking_uri` | `""` | see [MLflow](#mlflow) |
| `mlflow.experiment` | `domain-generalizable-segmentation.v0.1` | the smoke config has its own |
| `mlflow.log_every` | 10 | steps between two points of the curves |

`mlflow.log_every` and `eval.every` do not change what is learned, only what is recorded.

## Reproducing the results

The README's table is four settings with three seeds each. One process per seed, one core each:

```bash
for seed in 0 1 2; do uv run scripts/train.py --set run.seed=$seed & done; wait
for seed in 0 1 2; do uv run scripts/train.py --set run.seed=$seed --set model.kind=plain & done; wait
for seed in 0 1 2; do uv run scripts/train.py --set run.seed=$seed --set data.style_aug=false & done; wait
for seed in 0 1 2; do uv run scripts/train.py --set run.seed=$seed --set data.style_aug=false --set model.kind=plain & done; wait
```

Runs may start at the same time, on a new store too (on Windows, let the first one create the store before
starting the others). With the same CPU, PyTorch and number of threads, a seed gives the same weights every time;
otherwise the results can differ slightly.

## Using a checkpoint

```python
from sfunet.instances import group_instances
from sfunet.training import load_checkpoint, predict

net, threshold = load_checkpoint("checkpoints/sf-aug1-seed0-1a2b3c4d.pt")
outputs = predict(net, images)                          # images: (N, 3, H, W) float in 0-1, any size from 8 px up
objects = [found for out in outputs for found in group_instances(out, threshold)]
instance_map, classes = objects[0]                      # ids 1..K, 0 = background; id -> class, -1 = unknown
```

## Tests

```bash
uv run pytest                                           # about a minute: drawn scenes, no download, no server
uv run pytest tests/test_instances.py -x                # one file while fixing
```

## Layout

| Path | What it holds |
|---|---|
| `sfunet/model.py` | the network, its firewalls and the plain U-Net baseline |
| `sfunet/instances.py` | objects to training maps, and the network's maps back to objects |
| `sfunet/metrics.py` | panoptic quality |
| `sfunet/scenes.py` | the drawn benchmark and its five domains |
| `sfunet/augment.py` | style augmentations and pasted unknown objects |
| `sfunet/losses.py` | the loss terms |
| `sfunet/training.py` | the training run and the scores |
| `sfunet/tracking.py` | the MLflow store, and what surrounds a recorded run |
| `sfunet/config.py` | the config sections |
| `configs/` | `scenes.toml` (the published run), `smoke.toml` (a check of the plumbing) |
| `scripts/train.py` | the command line |
| `docs/dataset.md` | which real photos to use, and how to download them |
| `tests/` | the test suite |
