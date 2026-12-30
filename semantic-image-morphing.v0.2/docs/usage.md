# Semantic image morphing v0.2: usage guide

How to install, get the photos, train, watch the training, transfer an appearance and score. For the theory, the
architecture and the results read the [README](../README.md) first. Run every command from this folder
(`semantic-image-morphing.v0.2/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Transferring an appearance](#transferring-an-appearance-transferpy) ·
[The photos](#the-photos-get_datasetpy) · [Training](#training-trainpy) · [Watching it in MLflow](#watching-it-in-mlflow) ·
[Scoring](#scoring-evaluatepy) · [In Python](#in-python) · [Tests](#tests) · [Layout](#layout)

## Quick start

```bash
cd semantic-image-morphing.v0.2
uv sync --extra dev                                         # PyTorch (CPU wheels), MLflow, OpenCV, pytest

uv run scripts/transfer.py --a car.jpg --b dog.jpg --slow   # no training needed: outputs/transfer.png, about a minute

uv run scripts/train.py --config configs/smoke.toml         # half a minute, no download: does the training run?
uv run scripts/get_dataset.py                               # about 2.3 GB to download, 690 MB to keep
uv run scripts/train.py                                     # one painter: checkpoints/painter-seed0.pt
uv run scripts/transfer.py --a car.jpg --b dog.jpg          # the same transfer in one pass
```

If your CPU has AMX (Intel Xeon from 2023 on; `lscpu | grep amx`), add `--set run.bfloat16=true` to the training and
`--bfloat16` to the other scripts.

## Setup

`uv sync --extra dev` creates the environment. The config files, the MLflow record and the downloads that resume come
from [`../utils`](../../utils) (`stwm_utils`), installed as an editable package.

| Variable | What it does |
|---|---|
| `MLFLOW_TRACKING_URI` | where runs are recorded; default: the repository's own `../mlruns/mlflow.db` |
| `TORCH_HOME` | where the VGG16 weights go (528 MB, needed by everything except the smoke run and the tests); default: `~/.cache/torch` |

## Transferring an appearance: `transfer.py`

```bash
uv run scripts/transfer.py --a car.jpg --b dog.jpg                              # writes outputs/transfer.png
uv run scripts/transfer.py --a car.jpg --b dog.jpg --sheet outputs/sheet.png    # and every step on the way
uv run scripts/transfer.py --a car.jpg --b dog.jpg --box-a 40,60,420,300        # A's object is in this box
uv run scripts/transfer.py --a car.jpg --b fur.jpg --mask-a car.png --whole-b   # outline from a file, all of B
uv run scripts/transfer.py --a car.jpg --b dog.jpg --keep 0.2 --pieces 9        # more of B, in larger pieces
```

What goes in is two photos of any size. What comes out is photo A, at its own size, with its object redrawn. The program
needs to know what the object is in each photo. It searches for it, and `--sheet` shows what it found, in green. When
the search picks the wrong thing, give a box or a mask.

| Option | Default | What it does |
|---|---|---|
| `--a FILE` | required | the photo that gives the shape, the place and the background |
| `--b FILE` | required | the photo that gives the appearance |
| `--mask-a FILE`, `--mask-b FILE` | none | the object's outline: a picture of the photo's size, white on the object |
| `--box-a L,T,R,B`, `--box-b L,T,R,B` | none | a box around the object in pixels: left, top, right, bottom |
| `--whole-a`, `--whole-b` | off | the whole photo is the object: for a picture of fur, or to redraw a scene |
| `--keep 0..1` | `1` | how much of A's lines and folds stays inside its outline. Below 1 the pieces of B win, at 0 only the outline is left |
| `--pieces N` | `5` | size of the pieces of B that stay in one piece, in cells of 4 × 4 pixels: 0 = crumbs, 5 = eyes and stripes, 10 = half a face |
| `--checkpoint FILE` | `checkpoints/painter-seed0.pt` | the painter |
| `--slow` | off | fit the picture itself, 60 steps, instead of asking the painter. Needs no checkpoint |
| `--size PX` | `256` | side of the square around each object, a multiple of 16. The memory grows with its 4th power |
| `--bfloat16` | off | half precision: faster on CPUs with AMX, slower on others |
| `--out FILE` | `outputs/transfer.png` | the photo to write |
| `--sheet FILE` | none | A, B, their outlines, the bare patches and the result side by side |

## The photos: `get_dataset.py`

```bash
uv run scripts/get_dataset.py                               # fills dataset/
uv run scripts/get_dataset.py                               # again: checks it, and makes only what is missing
uv run scripts/get_dataset.py --sheet outputs/dataset.jpg   # look at it
```

COCO's labels stay in `dataset/raw/` (253 MB). Delete that folder once the photos are made: a complete dataset does not
need it again.

| Option | Default | What it does |
|---|---|---|
| `--out FOLDER` | `dataset/` | folder to fill |
| `--train N` | `12000` | photos to train on |
| `--val N` | `32` | photos to watch the training with |
| `--test N` | `104` | objects in `test/new/`, and as many in `test/familiar/` |
| `--seed N` | `0` | which photos are chosen |
| `--check` | off | say what is on the disk and stop |
| `--sheet FILE` | none | draw random photos of every folder |

**Other photos.** The training reads every picture below `train/` and `val/` of a folder and asks for nothing else, no
labels and no sorting. Put your own there and train with `--set data.root=mine`. Several thousand photos of many
different things work better than many photos of one.

## Training: `train.py`

```bash
uv run scripts/train.py                                             # the painter of the README
uv run scripts/train.py --set run.bfloat16=true --set run.seed=1    # another seed, on a CPU with AMX
uv run scripts/train.py --set loss.texture=1 --set run.name=rough   # another weight, another name
```

The checkpoint goes to `checkpoints/<name>-seed<seed>.pt` and is written at every validation. The options are
`--config PATH`, a TOML file over the defaults, and `--set KEY=VALUE`, which overrides one setting and can be repeated.
Every setting is a field of [`graft/config.py`](../graft/config.py):

| Setting | Default | What it does |
|---|---|---|
| `run.name`, `run.seed` | `painter`, `0` | name in MLflow and of the checkpoint; weights, photos, crops and sizes of the pieces |
| `run.threads` | `0` | CPU threads, 0 = all |
| `run.bfloat16` | `false` | half precision: about 3 times faster on a CPU with AMX, slower on others |
| `data.root` | `dataset` | folder with `train/` and `val/` |
| `data.size` | `128` | side of the training crops, a multiple of 16 |
| `data.zoom`, `data.turn` | `0.5`, `12` | smallest share of the photo's short side that a crop covers; largest rotation in degrees |
| `data.workers` | `1` | processes that read photos |
| `model.width`, `model.blocks` | `128`, `4` | channels and residual blocks at a quarter of the resolution |
| `loss.same` | `0.5` | weight of the pairs with a known answer |
| `loss.shape`, `loss.texture`, `loss.colour` | `8`, `0.5`, `2` | weights of A's shape, B's textures and B's colours in the other pairs |
| `train.steps`, `train.batch_size` | `2600`, `8` | |
| `train.same_share` | `0.25` | share of a batch that has a known answer |
| `train.pieces_max` | `6` | training pairs are matched with `pieces` from 0 to this |
| `train.lr`, `train.lr_min`, `train.warmup` | `5e-4`, `1e-5`, `50` | learning rate after the warm-up and at the end of the cosine; steps of the warm-up |
| `train.weight_decay`, `train.grad_clip` | `1e-4`, `5` | AdamW's weight decay; largest norm of the gradient |
| `train.log_every`, `train.eval_every` | `20`, `200` | steps between two points in MLflow, and between two validations |

## Watching it in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db      # http://127.0.0.1:5000
```

Open the experiment `semantic-image-morphing`. What to look at:

| Where | What it says | Healthy |
|---|---|---|
| `val/loss`, `val/mosaic_loss` | the loss on 16 pairs of photos never trained on, of the painter and of the bare patches | the first falls below the second within a few hundred steps |
| `train/same` | the pairs with a known answer | falls steadily. It is what makes the pictures look like photos |
| `train/copied`, `train/texture`, `train/colour`, `train/shape` | the parts of the loss of the other pairs, with their weights | noisy, because every batch has other photos: compare averages |
| image `painted` | A, B, the bare patches, and the painting with keep = 0, 0.5 and 1 | the seams go first, then A's lines come back |
| tag `estimated_finish` | when the training will end | |

## Scoring: `evaluate.py`

```bash
uv run scripts/evaluate.py checkpoints/painter-seed0.pt --part look --slow 10       # while choosing settings
uv run scripts/evaluate.py checkpoints/painter-seed*.pt --find                      # once, at the end
```

Every object takes the look of a random object of another kind. The table shows, for each way of doing it, the mean over
the pairs and its standard error.

| Column | Meaning | Best |
|---|---|---|
| `lines` | where A has its strongest edges, do the edges of the result run the same way? 0 = as often as by chance | 1 |
| `colour` | share of the distance from A's colours to B's that is covered | 1 |
| `texture` | the same for patches of 7 × 7 brightnesses at three scales | 1 |
| `seams` | jumps of brightness across the borders of the 4 × 4 cells, over those inside the cells | 1 |

| Option | Default | What it does |
|---|---|---|
| `--dataset FOLDER` | `dataset/` | where the photos are |
| `--part NAME` | `test/new`, `test/familiar` | folder of the dataset to score, repeatable |
| `--pairs N` | `0` | only the first N pairs of each part, 0 = all |
| `--slow N` | `24` | pairs of each part that the slow way does too, at 10 to 60 seconds each |
| `--pieces N` | `5` | size of the pieces of B, in cells |
| `--size PX` | `256` | side of the squares |
| `--find` | off | also look for every object without its outline, and compare with the outline |
| `--bfloat16` | off | half precision: faster on CPUs with AMX |
| `--out FOLDER` | `outputs/evaluate` | `scores.csv` with every pair, where colour and texture are distances to B and not yet shares, and the sheets |
| `--sheet N` | `12` | pairs of each part to draw |
| `--tracking-uri URI` | as in training | the MLflow store |

## In Python

```python
from stwm_utils.data import read_image, write_image
from graft.features import Features
from graft.objects import find_object
from graft.training import load_painter
from graft.transfer import cut_out, paint, paste, prepare

features, (painter, _) = Features(), load_painter("checkpoints/painter-seed0.pt")
car, dog = read_image("car.jpg"), read_image("dog.jpg")                     # (H, W, 3) uint8, RGB
car_mask, dog_mask = find_object(features, car), find_object(features, dog) # (H, W) bool, or your own

a, b = cut_out(car, car_mask, 256), cut_out(dog, dog_mask, 256)             # squares around the objects
pair = prepare(features, a, b, pieces=5)                                    # which patch of the dog goes where
square = paint(painter, pair, keep=1.0)                                     # (1, 3, 256, 256) in [0, 1]
write_image("furry-car.png", paste(car, car_mask, square, a.box))
```

## Tests

```bash
uv run pytest                                               # drawn pictures and random weights, half a minute
```

## Layout

| Path | What it holds |
|---|---|
| `graft/features.py` | the frozen VGG16 and what is done to its maps before they are compared |
| `graft/matching.py` | which patch of B goes where, and the copying |
| `graft/painter.py` | the network that is trained |
| `graft/objects.py` | finds the object of a photo |
| `graft/transfer.py` | two photos in, one photo out; the slow way |
| `graft/losses.py`, `graft/data.py`, `graft/training.py`, `graft/config.py` | the training |
| `graft/evaluate.py` | the scores |
