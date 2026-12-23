# WorldSwap v0.1: usage guide

How to install, get the data, train, watch the training in MLflow, score, build a world and swap a video. For what it
is, how it works and why, read the [README](../README.md) first. Run every command from this folder (`world-swap.v0.1/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Data](#data) · [Training](#training-trainpy) ·
[Watching it in MLflow](#watching-it-in-mlflow) · [Scoring](#scoring-evaluatepy) · [Worlds](#worlds-build_worldpy) ·
[Swapping a video](#swapping-a-video-swap_videopy) · [Speed and memory](#speed-and-memory) · [Tests](#tests) · [Layout](#layout)

## Quick start

```bash
cd world-swap.v0.1
uv sync --extra dev                                                 # PyTorch (CPU wheels), OpenCV, MLflow, pytest
uv run scripts/train.py --config configs/smoke.toml                 # half a minute on toy streets, no download
uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db  # look at that run: http://127.0.0.1:5000

uv run scripts/get_street_data.py --train 12000 --val 1000          # 2.9 GB, minutes (docs/dataset.md)
curl -L --create-dirs -o checkpoints/yolov8n-seg.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt
uv run scripts/train.py --config configs/street-finetune.toml       # from published weights: 24 minutes on 4 cores

uv run scripts/build_world.py configs/worlds/forest.toml            # the forest: worlds/forest.npz and a picture of it
uv run scripts/swap_video.py street.mp4 --side-by-side
```

The published weights are AGPL-3.0 (see "Licences" in the README). To avoid them, train `configs/street.toml` instead,
which starts from random weights, takes hours, and has not been run to the end yet.

Every script prints its options with `--help`. The sections below are the same options, with notes.

## Setup

`uv sync --extra dev` creates the environment. The configs, the checkpoint writer and the learning-rate schedule come
from [`../utils`](../../utils) (`stwm_utils`), installed as an editable package.

With an NVIDIA GPU, delete the two `pytorch-cpu` lines under `[tool.uv.sources]` in `pyproject.toml` before `uv sync`.
The training then picks the GPU by itself. It has not been tried on one yet: the numbers here are all from a CPU.

| Variable | What it does |
|---|---|
| `MLFLOW_TRACKING_URI` | where runs are recorded, e.g. `http://my-server:5000`; default: the repository's own `../mlruns/mlflow.db` |
| `MLFLOW_DISABLE_TELEMETRY` | set to `true` by the training unless you set it: MLflow then sends no usage statistics |
| `OMP_NUM_THREADS` | how many cores PyTorch uses. Two heavy PyTorch programs at once on the same cores slow each other down badly; give each its share |

## Data

[`docs/dataset.md`](dataset.md) explains which data, why, and how to check it.

```bash
uv run scripts/get_street_data.py --train 12000 --val 1000      # the set used for the numbers in the README
uv run scripts/show_data.py                                     # 12 training canvases, as the network sees them
uv run scripts/show_data.py --class "street lamp"               # 12 photos that show street lamps
```

| `get_street_data.py` | Default | What it does |
|---|---|---|
| `--train N` | `-1` (all) | training photos; those with lamps, poles, signs and bins come first |
| `--val N` | `1000` | validation photos, from COCO val2017 |
| `--side PX` | `640` | long side of the stored photos |
| `--quality Q` | `85` | JPEG quality of the stored photos |
| `--seed S` | `0` | which photos a limit keeps |
| `--out DIR` | `../datasets/street` | where the packs go |
| `--raw DIR` | `../datasets/street/raw` | where the label archives are kept |
| `--threads N` | `32` | parallel downloads |

| `show_data.py` | Default | What it does |
|---|---|---|
| `--data DIR` | `../datasets/street/train` | the pack to draw |
| `--whole` | off | whole photos instead of augmented mosaics |
| `--class NAME` | any | only photos that show this class (implies `--whole`) |
| `--count N` | `12` | how many pictures |
| `--size PX` | `416` | side of each picture |
| `--seed S` | `0` | which ones |
| `--out FILE` | `outputs/data.jpg` | the image to write |

## Training: `train.py`

```bash
uv run scripts/train.py --config configs/smoke.toml             # does everything run?
uv run scripts/train.py --config configs/overfit.toml           # can it learn eight photos by heart? (two minutes)
uv run scripts/train.py --config configs/street-finetune.toml   # the real one, from published COCO weights
uv run scripts/train.py --config configs/street.toml            # from random weights: hours, and nobody has run it to the end yet
uv run scripts/train.py --resume checkpoints/street-finetune/last.pt     # go on after a stop, in the same MLflow run
```

| Option | Default | What it does |
|---|---|---|
| `--config FILE` | the defaults below | TOML file with the settings that differ |
| `--set SECTION.KEY=VALUE` | | change one setting, on top of the file (repeatable) |
| `--resume FILE` | | continue from a `last.pt`; its own settings are used, `--set` still applies |

**Stopping.** Press Ctrl-C once: the step under way ends, `last.pt` is written, and the run is marked as killed. The
resumed run gives bit for bit the weights that the uninterrupted one would have given. Press it twice to stop at once.
A run writes `last.pt` (everything needed to resume) and `best.pt` (the averaged weights with the best mask AP) into
`run.ckpt_dir`; starting a second run with the same folder overwrites them.

The settings, all in [`worldswap/config.py`](../worldswap/config.py):

| Setting | Default | What it does |
|---|---|---|
| `run.name` | `street` | name of the run in MLflow |
| `run.seed` | `0` | batches and starting weights |
| `run.threads` | `0` | CPU threads of the step; 0 = one per core |
| `run.device` | `auto` | a GPU if there is one; or `cpu`, `cuda`, `mps` |
| `run.ckpt_dir` | `checkpoints/street` | where the checkpoints go |
| `data.train`, `data.val` | `../datasets/street/...` | the packs |
| `data.train_limit`, `data.val_limit` | `0` | only the first photos; 0 = all |
| `data.synthetic` | `false` | toy streets instead of a pack |
| `data.workers` | `-1` | processes that prepare batches; -1 = 2 with a GPU, none on a CPU |
| `data.rare` | `0.05` | photos with a class seen in fewer than this share of photos are drawn more often |
| `augment.mosaic` | `1.0` | chance of joining four photos into one |
| `augment.zoom` | `[0.5, 1.5]` | size of a photo relative to the canvas |
| `augment.flip`, `hue`, `saturation`, `value` | `0.5`, `0.015`, `0.7`, `0.4` | mirroring and colour jitter |
| `model.width` | `0.25` | channel multiplier; 0.25 = 3.4 M weights |
| `model.class_width` | `80` | channels of the class branch; 80 fits the published weights |
| `model.init` | none | checkpoint to start from: one of yours, or a published `yolov8*-seg.pt` |
| `train.steps`, `train.batch` | `30000`, `16` | length, images per batch |
| `train.accumulate` | `1` | batches per optimizer step: a larger effective batch in the same memory |
| `train.sizes`, `train.shares` | `[224, 320, 416]`, `[0.4, 0.3, 0.3]` | image side over the run, and the share of the steps at each |
| `train.lr`, `train.weight_decay` | `2e-3`, `0.01` | AdamW, with a cosine schedule |
| `train.body_lr` | `1` | learning rate of everything but the last class layers, as a share of `train.lr`. With `model.init`, use about 0.03 |
| `train.keep_norms` | `false` | batch norms keep the statistics of `model.init` instead of measuring each batch |
| `train.warmup`, `train.grad_clip` | `500`, `10` | steps of linear warm-up; largest gradient norm |
| `train.freeze` | `0` | share of the steps during which the backbone stays as `model.init` left it |
| `train.plain_tail` | `0.1` | last share of the steps on single photos instead of mosaics |
| `train.ema` | `0.9998` | moving average of the weights: over the last ninth of the steps so far, and never more than 1 / (1 - ema) steps |
| `train.precision` | `auto` | `bf16`, `fp32`, or whichever of the two is faster here |
| `train.log_every`, `eval_every`, `ckpt_every` | `10`, `1000`, `500` | in steps |
| `loss.box`, `cls`, `dfl`, `mask` | `7.5`, `0.5`, `1.5`, `7.5` | weights of the four losses |
| `loss.points` | `128` | mask points per object; 0 = the whole box |
| `eval.size`, `eval.batch` | `416`, `16` | validation photos |
| `eval.confidence` | `0.01` | detections below it are not ranked |
| `eval.preview` | `8` | photos drawn at every evaluation |
| `track.uri` | none | tracking URI; none = `$MLFLOW_TRACKING_URI`, else `../mlruns/mlflow.db` |
| `track.experiment` | `world-swap.v0.1` | MLflow experiment |
| `track.system_every` | `10` | seconds between CPU, RAM, disk and GPU readings; 0 = none |
| `track.log_model` | `true` | store the best weights as an MLflow model at the end |

**Too slow, or out of memory?** In this order: smaller `train.sizes`, then `train.batch=8` with `train.accumulate=2`
(same step, half the memory), then fewer `train.steps`. Lower `train.lr` when the training stops with "the gradient is nan".

## Watching it in MLflow

Start the page in a second terminal, before or during the training:

```bash
uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db
```

Open http://127.0.0.1:5000. **MLflow 3 opens in its view for language models: choose "Model training" at the top left**,
then the experiment `world-swap.v0.1`. The curves move while the run goes on (they arrive every five seconds or so).

| Where | What you find |
|---|---|
| **Overview** | every setting as a parameter; tags with the commit, the CPU, the precision that was picked, the starting weights |
| **Model metrics** | `train/loss` and its four parts, `train/grad_norm`, `train/lr`, `train/image_side`; `val/ap`, `val/ap50` and `val/ap50/<class>`; `speed/images_per_s`, `speed/waiting_for_data`, `speed/peak_ram_gb` |
| **System metrics** | CPU, memory, disk, network and GPU over time |
| **Artifacts** | `images/val_labels_above_model_below`: the same eight photos at every evaluation, labels in one row, the network below; `checkpoints/best.pt`; the model |

How to read it:

- `train/loss` never goes near zero: mosaics are hard and many objects are hidden. Its *slope* matters. It jumps when
  the image size changes and when mosaics end; look at `train/image_side` before you worry.
- `val/ap` is the score that counts. A run from published weights has a point at step 0: that is the number to beat.
- **Loss down and `val/ap` down together** means the starting weights are being forgotten faster than the new classes
  are learned. Lower `train.body_lr`, not `train.lr`. This page is how that was found here (README, "What did not work").
- `speed/waiting_for_data` near 0.1 is normal on a CPU. With a GPU, raise `data.workers` when it is above that.
- To compare runs, tick them in the list and press Compare.

**The model.** The best weights are also stored as an MLflow model called `segmenter`, a traced graph that needs none of
this code:

```python
import mlflow, torch
mlflow.set_tracking_uri("sqlite:///../mlruns/mlflow.db")
model = mlflow.pytorch.load_model("runs:/<run id>/segmenter")       # the id is on the run's page
boxes, scores, coefficients, prototypes = model(torch.rand(1, 3, 416, 416))
```

**Another place.** Start a server with `mlflow server --host 0.0.0.0 --port 5000` on the machine that should keep the
runs, and set `MLFLOW_TRACKING_URI=http://that-machine:5000` before training. Nothing else changes.

## Scoring: `evaluate.py`

```bash
uv run scripts/evaluate.py checkpoints/street-finetune/best.pt --picture outputs/found.jpg
uv run scripts/evaluate.py checkpoints/yolov8n-seg.pt           # the published weights, on the classes they know
```

| Option | Default | What it does |
|---|---|---|
| `weights` | | `best.pt` or `last.pt` of a run, or a published `yolov8n-seg.pt` |
| `--data DIR` | `../datasets/street/val` | the pack to score on |
| `--limit N` | `0` (all) | only the first photos |
| `--size PX` | `416` | long side of the photos; small lamps need more |
| `--batch N` | `16` | photos at a time |
| `--confidence X` | `0.01` | least score of a detection |
| `--store` | off | keep the start scores measured here in the checkpoint, for `swap_video.py` |
| `--picture FILE` | none | draw eight photos, labels above and detections below |

The last column, *start score*, is the score from which a detection of that class may start an object of a video. The
training stores the ones it measures at `eval.size`; `--size 640 --store` replaces them with those of the size that the
video uses, which is worth the 40 seconds.

## Worlds: `build_world.py`

```bash
uv run scripts/build_world.py configs/worlds/forest.toml        # worlds/forest.npz + worlds/forest.jpg
uv run scripts/build_world.py configs/worlds/savanna.toml
```

| Option | Default | What it does |
|---|---|---|
| `recipe` | | TOML file with photos, outlines and what to grow |
| `--out FILE` | `worlds/<recipe>.npz` | the world |
| `--cache DIR` | `cache/photos` | downloaded photos are kept here |

**Your own world.** Copy a recipe. `[main]` is the photo that sets the light, with the outline of its leaves;
`[bark]` is a box of tree bark; each `[[grow]]` makes trees or bushes out of them; each `[[cutout]]` cuts one thing out
of a photo. A photo is a path next to the recipe or `coco:<id>`; outlines are `x, y, x, y, ...` from 0 to 1. Every
`concept` needs a role in `CONCEPTS` ([`worldswap/classes.py`](../worldswap/classes.py)): height, shape, moves, alive.
That is all the world map looks at to decide who replaces whom.

## Swapping a video: `swap_video.py`

```bash
uv run scripts/swap_video.py street.mp4
uv run scripts/swap_video.py street.mp4 --world worlds/savanna.npz --side-by-side
uv run scripts/swap_video.py drive.mp4 --moving-camera --swap car=rock --swap "street lamp=tree"
```

| Option | Default | What it does |
|---|---|---|
| `video` | | input video |
| `--weights FILE` | `checkpoints/street-finetune/best.pt` | the segmenter; a published `yolov8n-seg.pt` works too, without lamps, poles, signs and bins |
| `--world FILE` | `worlds/forest.npz` | the reference world |
| `--swap CLASS=CONCEPT` | by role | decide one pair by hand (repeatable) |
| `--moving-camera` | off | follow the camera: hand-held or driving videos |
| `--tint X` | `0` | 0-1: move the whole picture towards the light of the world |
| `--start-score CLASS=X` | measured in training | score from which a detection may start an object of that class; `X` alone sets all classes (repeatable). Lower finds more lamps, and more things that are not there |
| `--size PX` | `640` | long side of the frame the segmenter sees; smaller is faster, and loses small things |
| `--out FILE` | `outputs/<video>-<world>.mp4` | the video to write |
| `--side-by-side` | off | the original on the left |
| `--start N`, `--frames N` | `0`, `0` (to the end) | only a part |

It prints the time of each stage. In a program of your own, call the two objects it uses:

```python
from worldswap.checkpoint import load_start_scores
from worldswap.runtime import WorldSwap
from worldswap.segment import VideoSegmenter
from worldswap.sprites import load_world

weights = "checkpoints/street-finetune/best.pt"
segment = VideoSegmenter(weights)
swap = WorldSwap(load_world("worlds/forest.npz"), segment.names, fps=30, start_scores=load_start_scores(weights))
new_frame = swap(frame, segment(frame))             # uint8 BGR, one call per frame, in order
```

## Speed and memory

```bash
uv run scripts/benchmark_training.py                            # one training step, adding one saving at a time
uv run scripts/benchmark_training.py --toy --size 160           # without any download
```

| Option | Default | What it does |
|---|---|---|
| `--size PX`, `--batch N` | `416`, `16` | the step |
| `--steps N` | `9` | steps per row; the first two are not counted |
| `--threads N` | `0` | CPU threads; 0 = one per core |
| `--data DIR` | `../datasets/street/train` | the pack |
| `--toy` | off | toy streets instead |

Run it on an idle machine: a second program changes the numbers more than some of the savings do.

## Tests

```bash
uv run pytest               # about a minute, no download
```

## Layout

| File | What it holds |
|---|---|
| `worldswap/model.py` | the segmenter |
| `worldswap/classes.py` | the 30 classes, their label sources, and the roles of things |
| `worldswap/data.py` | packed photos, batches, mosaics |
| `worldswap/losses.py` | assignment and the four losses |
| `worldswap/training.py` | the training loop |
| `worldswap/tracking.py` | everything MLflow |
| `worldswap/evaluate.py`, `metrics.py`, `postprocess.py` | detections, mask AP, pictures |
| `worldswap/checkpoint.py`, `device.py`, `config.py`, `synthetic.py` | reading weights, choosing device and precision, settings, toy streets |
| `worldswap/segment.py`, `runtime.py` | a video frame to objects; objects to a new frame |
| `worldswap/tracks.py`, `background.py`, `fill.py`, `light.py` | following objects, the clean background, filling holes, relighting |
| `worldswap/sprites.py`, `grow.py` | the reference world |
| `configs/` | training settings; `configs/worlds/`: recipes of worlds |
| `scripts/` | the commands above |
