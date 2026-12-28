# World transfer models: usage guide

How to install, train, watch the training in MLflow, run the networks, score and draw. For what the two models are, why
they are built this way and what they gave, read the [README](../README.md) first. Run every command from this folder
(`world-transfer-model/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Training](#training-trainpy) ·
[Watching it in MLflow](#watching-it-in-mlflow) · [Inference](#inference-inferpy) ·
[Scoring and drawing](#scoring-and-drawing-evaluatepy) ·
[One transformation at a time](#one-transformation-at-a-time-shape_or_colourpy) ·
[The photo dataset](#the-photo-dataset-get_datasetpy) · [Checks on real data](#checks-on-real-data) ·
[The knobs, in Python](#the-knobs-in-python) · [Tests](#tests) · [Layout](#layout)

## Quick start

```bash
cd world-transfer-model
uv sync --extra dev                                         # PyTorch (CPU wheels), MLflow, OpenCV, pytest
uv run scripts/train.py --config configs/smoke.toml         # a few seconds: does everything run?

uv run scripts/train.py                                     # proposal A, Token WTM
uv run scripts/train.py --set model.kind=field              # proposal B, Field WTM
uv run scripts/infer.py checkpoints/token-seed0.pt checkpoints/field-seed0.pt    # one scene: what goes in and out
uv run scripts/evaluate.py checkpoints/token-seed0.pt checkpoints/field-seed0.pt --sheets outputs
```

No download: the worlds are drawn by the code. The last command writes PNG sheets that show the input, the true
counterpart, the paste baseline and both models side by side.

## Setup

`uv sync --extra dev` creates the environment. The configs, the learning-rate schedule and the MLflow record come from
[`../utils`](../../utils) (`stwm_utils`), installed as an editable package.

| Variable | What it does |
|---|---|
| `MLFLOW_TRACKING_URI` | where runs are recorded; default: the repository's own `../mlruns/mlflow.db` |
| `OMP_NUM_THREADS` | how many cores PyTorch uses. These networks are small: four runs with one core each finish sooner than four runs in a row with four cores (add `--set run.threads=1`) |

## Training: `train.py`

```bash
# the comparison of the README, seed 0; repeat with run.seed=1 (the last command is the first version of Field WTM)
uv run scripts/train.py --set run.seed=0
uv run scripts/train.py --set run.seed=0 --set model.kind=field
uv run scripts/train.py --set run.seed=0 --set data.follow=0                                   # ablation: other entities only
uv run scripts/train.py --set run.seed=0 --set data.follow=0 --set model.whole_world=true      # ablation: one code per world
uv run scripts/train.py --set run.seed=0 --set model.kind=field --set data.fake_shadows=false  # ablation: leaked shadows
uv run scripts/train.py --set run.seed=0 --set model.kind=field --set data.fake_shadows=false --set model.keep_input=false
uv run scripts/train.py --set run.name=judge --set model.kind=judge --set data.worlds=500 --set train.steps=2000
```

Every setting is a field of [`wtm/config.py`](../wtm/config.py), with its comment. The ones worth playing with:

| Setting | Default | What it does |
|---|---|---|
| `model.kind` | `token` | `token` = proposal A, `field` = proposal B, `judge` = the ruler of the tolerance test |
| `model.whole_world` | `false` | every object gets the average of the whole bank instead of its own matches |
| `model.keep_input` | `true` | Field WTM: the output is the input times a gain, with new paint where a mask asks for it |
| `data.fake_shadows` | `true` | Field WTM: the training inputs hold rough shadows instead of the answer's own |
| `data.follow` | `1.0` | share of the training objects whose best match is a damaged cut-out of the target itself |
| `data.worlds` | `100` | how many worlds the training sees |
| `data.k` | `4` | entities retrieved per object in training |
| `data.variety` | `3.0` | how much objects of a kind differ; 3 is as much as in COCO photos |
| `run.bfloat16` | `false` | half precision: faster on a CPU with AMX or AVX512-BF16, slower on others |

## Watching it in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db      # http://127.0.0.1:5000
```

Open the experiment `world-transfer-model`. The page of a run says what the network is, how fast it trains and when it
will be done:

| Where | What it says |
|---|---|
| Description | what the network does, and which error to look at |
| tag `steps` | steps done, of how many: `51/3000` |
| metric `speed/steps_per_s` | training steps per second since the previous point; a lasting drop usually means that something else is using the CPU |
| tag `estimated_finish` | when the training will end, at its average speed so far, with the time zone of the machine that trains |

The tags and the speed change at every logged step, which is one in 50 (`train.log_every`). The last two start at the
second logged step: with `--set train.log_every=10` they come sooner.

`val/picture` is the error on 12 worlds that are never trained on: if it stops falling while `train/picture` goes on, the
network is learning worlds by heart, and `data.worlds` should grow.

## Inference: `infer.py`

```bash
uv run scripts/infer.py checkpoints/token-seed0.pt                                  # scene 0, to a world that the seed picks
uv run scripts/infer.py checkpoints/token-seed0.pt checkpoints/field-seed0.pt --seed 3 --world 12 --size 0.1
uv run scripts/infer.py checkpoints/token-seed0.pt --seed 3 --world 5               # the same scene, to another world
uv run scripts/infer.py checkpoints/token-seed0.pt --seed 3 --world 5 --size inf --position inf --light inf
```

The weights are not in git. `train.py` writes them into `checkpoints/`, and the smoke run's `checkpoints/smoke.pt` works
too, but it has learned nothing. The second command writes this to `outputs/infer.png`:

![The four inputs of the networks above; the two results and the true counterpart below](images/inference.png)

*Above, what goes in. Below, what comes out, next to the right answer. In the bank, the four matches of an object are
outlined in the colour of its box, the best one thicker.*

Both networks are called in the same way, `net(image, seen, plan, bank)`, and each option decides one of these inputs:

| Input | What it is | Decided by | On a photo, it would come from |
|---|---|---|---|
| `image` | the picture, (1, 3, 64, 64), colours 0 to 1 | `--seed`, `--source` | the photo |
| `seen` | what is in the picture: purpose, place, size and mask of each object, and the light | the same scene | a segmenter, and a word vector for each name it gives |
| `bank` | the target world: 30 cut-outs with their purposes. Another world is another bank, with the same weights | `--world` | a folder of cut-outs, named |
| `plan` | what to draw and where: the matches of each object, its new box, the new light. Computed from `seen` and `bank`, with no weights | the thresholds, `--k` | the same code |

So a threshold never enters a network: it changes the plan, and the network draws the plan. The script prints the plan
too, next to what the world would like without thresholds.

| Option | Default | What it does |
|---|---|---|
| `--seed N` | `0` | which scene is drawn |
| `--source W` | picked by the seed | world the scene is in, 0 to 19. No network was trained on these 20 worlds |
| `--world W` | picked by the seed | world to send it to, 0 to 19. The scene stays the same |
| `--size T`, `--position T`, `--light T` | `0` | how far each may go toward the world's habits; units [below](#the-knobs-in-python) |
| `--purpose T` | `2` | objects with no counterpart within this cosine distance stay as they are. At 2 none does; try 0.2 to 0.4, where 62% to 4% of the objects stay |
| `--k K` | `4` | matches per object, 1 to 30 |
| `--out FILE` | `outputs/infer.png` | picture to write |

**A photo of your own does not work yet.** The last column of the first table says what is missing: a segmenter for
`seen` and real cut-outs for `bank`. The networks would also have to be trained on photos, because so far they have only
seen drawings of 64x64 pixels.

## Scoring and drawing: `evaluate.py`

```bash
uv run scripts/evaluate.py checkpoints/token-seed*.pt checkpoints/field-seed*.pt --judge checkpoints/judge.pt --out results.json
uv run scripts/evaluate.py checkpoints/token-seed0.pt checkpoints/field-seed0.pt --sheets outputs
```

Checkpoints that differ only in the seed are averaged, and `~` shows the distance between the seeds. Every network has
two rows: alone, and `+ detail`, followed by the step that puts the input's fine detail back where nothing changed. The
README's results and the drawings are with it. The columns:

| Column | Meaning | Best |
|---|---|---|
| `objects`, `elsewhere`, `whole` | mean absolute colour error against the true counterpart, 0 to 1 | 0 |
| `shadow_kept` | contrast of the new objects' shadows, over the true contrast | 1 |
| `old_shadow` | contrast left where only the input had a shadow | 0 |
| `marks_kept` | contrast of the ground marks that no segmenter reports | 1 |
| `sharpness` | strength of the edges inside the new objects, over the true one | 1 |
| `right_world` | lone objects that look more like the target world than like any other | see the README |

| Option | Default | What it does |
|---|---|---|
| `--judge FILE` | none | adds the tolerance test: asked movement against movement measured on the pictures |
| `--scenes N` | `512` | scenes per table of worlds |
| `--k K` | `4` | entities retrieved per object; any value works without retraining |
| `--sheets FOLDER` | none | only draw the first six scenes of worlds never seen |
| `--out FILE` | none | every number as JSON |

## One transformation at a time: `shape_or_colour.py`

```bash
uv run scripts/shape_or_colour.py checkpoints/token-seed*.pt --sheet outputs/parts.png
```

Token WTM keeps shape and colour in two parts of its code. This script takes the shape of one entity and the colours of
its match in another world, prints which of the two the drawing resembles, and draws eight pairs.

## Checks on real data

Two questions the drawn worlds can't answer have their own scripts. Both print their download address with `--help`.

```bash
uv run scripts/purpose_matching.py ../datasets/words --show             # does a car find a carriage? (0.8 GB download)
uv run scripts/silhouettes.py ../datasets/coco/annotations_trainval2017.zip    # how alike are two real cars? (241 MB)
uv run scripts/purpose_matching.py ../datasets/words --coco ../datasets/coco/annotations_trainval2017.zip   # pictures as prompts
```

## The photo dataset: `get_dataset.py`

```bash
uv run scripts/get_dataset.py                               # dataset/train, dataset/val, dataset/test: about 3 GB, minutes
uv run scripts/get_dataset.py                               # again: checks it, and downloads only what is missing
uv run scripts/get_dataset.py --check                       # only say what is there and what is missing
uv run scripts/get_dataset.py --train 2000                  # more photos: only the new ones are downloaded
uv run scripts/get_dataset.py --sheet outputs/dataset.jpg   # draw examples of what is there
```

Real photos sorted by world, with every object cut out and named. Training does not read them yet. What they are, why
the split looks the way it does, how a stopped run goes on and how to add a world: [`docs/dataset.md`](dataset.md).

Stop it with Ctrl-C whenever you like, and run the same command again: it goes on from there, also inside an archive that
was half downloaded. The first five options keep the value of the last run when they are left out; the defaults are those of
the first.

| Option | Default | What it does |
|---|---|---|
| `--train N`, `--val N`, `--test N` | `1000`, `100`, `-1` | photos of each world in each folder; -1 is all there are, 0 is none. Photos that are no longer asked for move to `spare/` |
| `--side PX` | `512` | long side of the stored photos. A folder keeps its size: another one needs another `--out` |
| `--seed N` | `0` | which photos a limit keeps |
| `--worlds FILE` | `configs/worlds.toml` | the worlds to look for |
| `--out FOLDER` | `dataset` | where train, val and test go |
| `--raw FOLDER` | `dataset/raw` | where the label archives are kept, 2.4 GB |
| `--threads N` | `32` | parallel downloads |
| `--check` | off | only say what is there and what is missing |
| `--sheet FILE` | none | only draw random photos of each world of `--out`, with their objects tinted and named |

## The knobs, in Python

The thresholds and k are arguments of the plan, so the same network answers all of these:

```python
import torch
from wtm.evaluate import network_transfer, run, transfer_set
from wtm.tolerance import Tolerances
from wtm.training import load_checkpoint
from wtm.worlds import make_worlds

net = load_checkpoint("checkpoints/token-seed0.pt")             # network_transfer(net, detail=True) adds the last step
t = transfer_set(make_worlds(20, seed=2000), n=8, per_purpose=5, seed=7)

strict = run(network_transfer(net), t, Tolerances())                                    # the input's geometry
free = run(network_transfer(net), t, Tolerances(size=float("inf")))                     # the world's natural sizes
one = run(network_transfer(net), t, Tolerances(size=0.1, position=0.2, light=0.1), k=1) # one match, small freedom
picky = run(network_transfer(net), t, Tolerances(purpose=0.5))                          # no analogue: keep the object
```

| Threshold | Unit | 0 means | `inf` means |
|---|---|---|---|
| `position` | object sizes | the input's place | the height above the ground that is usual in the world |
| `size` | change of the log size, 0.1 is about 10% | the input's size | the world's natural size |
| `light` | change of the log gain and of the direction | the input's light | the world's usual light |
| `purpose` | cosine distance to the nearest entity, default 2 | keep every object that has no perfect match | replace everything |

## Tests

```bash
uv run pytest                                               # synthetic data, about a minute
```

## Layout

| Path | What it holds |
|---|---|
| `wtm/worlds.py` | the drawn worlds and the renderer |
| `wtm/bank.py`, `wtm/tolerance.py` | the shared part: bank, matching, plan, thresholds. No weights |
| `wtm/paste.py` | the baseline, which also writes the training inputs of proposal B, and the last step `keep_detail` |
| `wtm/layers.py` | encoder of cut-outs and entity mixer, used by both models |
| `wtm/token_model.py`, `wtm/field_model.py` | proposal A, proposal B |
| `wtm/training.py`, `wtm/config.py` | losses, batches, training loop, settings |
| `wtm/evaluate.py`, `wtm/judge.py` | scores, and the small network that measures boxes on pictures |
| `scripts/infer.py` | one scene through the networks, with all their inputs drawn |
| `scripts/get_dataset.py`, `configs/worlds.toml` | the photo dataset, and which worlds it looks for |
| `docs/architecture-draft.md` | the definition of the task both models start from |
