# Semantic image morphing: usage guide

How to install, get the photos, train, watch the training, morph and score. For the theory, the architecture and the
results read the [README](../README.md) first. Run every command from this folder (`semantic-image-morphing/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [The photos](#the-photos-get_datasetpy) ·
[Training](#training-trainpy) · [Watching it in MLflow](#watching-it-in-mlflow) · [Morphing](#morphing-morphpy) ·
[Scoring](#scoring-evaluatepy) · [In Python](#in-python) · [Tests](#tests) · [Layout](#layout)

## Quick start

```bash
cd semantic-image-morphing
uv sync --extra dev                                         # PyTorch (CPU wheels), MLflow, OpenCV, pytest
uv run scripts/train.py --config configs/smoke.toml         # a few seconds, no download: does everything run?

uv run scripts/get_dataset.py                               # 2.8 GB to download, 110 MB to keep
uv run scripts/train.py --set run.name=car-dog              # the baseline
uv run scripts/morph.py checkpoints/car-dog.pt              # a car becomes a dog: outputs/morph.png and morph.gif
```

If your CPU has AMX (Intel Xeon from 2023 on; `lscpu | grep amx`), add `--set run.bfloat16=true` to the training.

## Setup

`uv sync --extra dev` creates the environment. The config files, the MLflow record and the downloads that resume come
from [`../utils`](../../utils) (`stwm_utils`), installed as an editable package.

| Variable | What it does |
|---|---|
| `MLFLOW_TRACKING_URI` | where runs are recorded; default: the repository's own `../mlruns/mlflow.db` |
| `TORCH_HOME` | where the VGG16 weights go (528 MB, only for the perceptual loss and for `evaluate.py`); default: `~/.cache/torch` |

## The photos: `get_dataset.py`

```bash
uv run scripts/get_dataset.py                               # fills dataset/train, dataset/val and dataset/test
uv run scripts/get_dataset.py                               # again: checks them, and makes only what is missing
uv run scripts/get_dataset.py --sheet outputs/dataset.jpg   # look at them
```

The two archives stay in `dataset/raw/`. Delete that folder once the photos are made: a complete dataset does not need
it again.

| Option | Default | What it does |
|---|---|---|
| `--out FOLDER` | `dataset/` | folder to fill |
| `--side N` | `128` | side of the stored squares in pixels. 128 serves networks of 64 and of 128 |
| `--seed N` | `0` | which photos are held out |
| `--check` | off | say what is on the disk and stop |
| `--sheet FILE` | none | draw 24 random photos of each folder |

**Two other domains.** The code reads folders, and knows nothing about cars or dogs. Put square pictures in
`mine/train/<domain>/`, `mine/val/<domain>/` and `mine/test/<domain>/`, and train with `--set data.root=mine`. A few
thousand pictures per domain with the object in the same place work best. With more than two domains all of them are
learned, and the scripts morph between the first two in alphabetical order.

## Training: `train.py`

```bash
uv run scripts/train.py                                     # the baseline: squared error + KL
uv run scripts/train.py --config configs/perceptual.toml    # with the VGG16 term: sharper, about 5 times slower
uv run scripts/train.py --set loss.beta=0.1 --set run.seed=1
uv run scripts/train.py --set data.image_size=128 --set model.latent_dim=256    # larger pictures, not tried on photos yet
```

The checkpoint goes to `checkpoints/<name of the run>.pt` and holds the epoch with the lowest validation loss. Every
setting is a field of [`morphing/config.py`](../morphing/config.py), with its comment:

| Setting | Default | What it does |
|---|---|---|
| `run.name` | says what differs | name in MLflow and of the checkpoint |
| `run.seed` | `0` | weights, order of the photos, augmentation, noise |
| `run.threads` | `0` | CPU threads, 0 = all |
| `run.bfloat16` | `false` | half precision: 2 to 5 times faster on a CPU with AMX, slower on others |
| `data.root` | `dataset` | folder with `train/`, `val/` and `test/` |
| `data.image_size` | `64` | side of the pictures, a power of two |
| `data.flip`, `data.crop_area` | `0.5`, `0.9` | chance of a mirrored picture; smallest share of the photo a training crop covers |
| `data.jitter` | `0` | largest change of brightness, contrast and saturation; 0.1 is mild |
| `data.workers` | `2` | processes that read photos |
| `model.latent_dim`, `model.width` | `128`, `32` | numbers per code; channels of the first block |
| `loss.beta` | `1` | weight of the KL divergence, for the squared error *summed* over the picture |
| `loss.warmup` | `0.15` | share of the epochs in which beta grows from 0 |
| `loss.perceptual` | `0` | weight of the VGG16 term, 0.1 to 1; 0 = off |
| `train.epochs`, `train.batch_size` | `100`, `64` | an epoch shows every dog once and as many cars |
| `train.lr`, `train.lr_min` | `1e-3`, `1e-5` | learning rate at the start and at the end of the cosine |
| `train.weight_decay`, `train.grad_clip` | `1e-4`, `1` | AdamW's weight decay; largest norm of the gradient |
| `train.log_every`, `train.eval_every` | `50`, `10` | steps between two points in MLflow; epochs between two validations |

## Watching it in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db      # http://127.0.0.1:5000
```

Open the experiment `semantic-image-morphing`. What to look at:

| Where | What it says | Healthy |
|---|---|---|
| `train/recon`, `train/kl`, `train/loss` | the parts of the loss, without their weights, and the sum with them | `recon` falls. `kl` jumps up while beta is small, then comes down |
| `val/loss` | the loss with the full beta on photos never trained on | falls and flattens. If it rises while `train/loss` falls, the network is learning photos by heart |
| `val/used_dimensions` | latent numbers that carry more than 0.01 nats | above 0. At 0 the posterior has collapsed: lower `loss.beta` |
| `val/psnr` | how close the reconstructions are, in dB | rises |
| image `morph` | four validation cars becoming four validation dogs | the middle looks like one thing, not like two on top of each other |
| tag `estimated_finish` | when the training will end | |

## Morphing: `morph.py`

```bash
uv run scripts/morph.py checkpoints/car-dog.pt                                  # test pair 0
uv run scripts/morph.py checkpoints/car-dog.pt --pair 7 --compare               # with lerp and a cross-fade below
uv run scripts/morph.py checkpoints/car-dog.pt --a my-car.jpg --b my-dog.jpg    # photos of your own
```

What goes in is a checkpoint and two photos. Each photo is cut to the largest square in its middle and scaled to the
size of the network, so the car should fill the photo and the dog's face should be close. What comes out is a strip
(photo, the morph, photo) and an animation that goes there and back.

| Option | Default | What it does |
|---|---|---|
| `--a FILE`, `--b FILE` | test photos | the two ends |
| `--pair N` | `0` | which test photos to take where `--a` or `--b` is not given |
| `--dataset FOLDER` | `dataset/test` | where the test photos are |
| `--path slerp\|lerp` | `slerp` | the arc or the straight line |
| `--steps N` | `10` | pictures in the strip, both ends included |
| `--compare` | off | add the other path and a cross-fade of the photos as rows of the strip |
| `--out FILE` | `outputs/morph.png` | strip to write; the animation goes beside it as `.gif` |
| `--gif-steps N` | `40` | pictures in the animation, one way; 0 = no animation |
| `--zoom N` | `3` | screen pixels per pixel |

## Scoring: `evaluate.py`

```bash
uv run scripts/evaluate.py checkpoints/vae64-*.pt --split val                   # while choosing settings
uv run scripts/evaluate.py checkpoints/vae64-*.pt --out outputs/scores.json     # once, at the end
uv run scripts/evaluate.py checkpoints/car-dog.pt --sheet outputs/pairs.png     # look at it: the first 8 pairs
```

Checkpoints that differ only in the seed share a line: their mean, and after `~` how far apart they are. The first run
downloads the VGG16 weights.

| Table | Column | Meaning | Best |
|---|---|---|---|
| `photos` | `psnr`, `ssim` | how close the reconstructions are to the photos | high, 1 |
| | `sharpness` | edges of the reconstructions, over those of the photos | 1 |
| `codes` | `kl` | what a code tells about its photo, in nats (0.69 nats = 1 bit) | |
| | `mean_length`, `sampled_length` | distance of the codes from the origin, without and with their noise | `shell` |
| | `cosine` | between the codes of two photos: 0 = at right angles | |
| `middle: ...` | `novelty` | share of the middle picture that no mix of the two ends and of the origin's picture explains | above the cross-fade's 0 |
| | `strangeness` | distance of the middles from pictures the decoder draws for photos (a kernel distance on VGG16 features); 1 = as far as a car is from a dog. Another draw of photos moves it by about a tenth: compare rows, not runs on other photos | the one of `middle: ends`, about 0 |
| | `sharpness` | edges in the middle, over those of the ends | 1 |
| | `jump` | largest step of the morph, as a share of the whole way | 0.11, equal steps |

| Option | Default | What it does |
|---|---|---|
| `--split test\|val` | `test` | which photos |
| `--pairs N` | `250` | random pairs to morph |
| `--dataset FOLDER` | `dataset/` | where the photos are |
| `--out FILE` | none | every number as JSON |
| `--sheet FILE` | none | only draw the first 8 pairs with the first network |

## In Python

```python
import torch
from morphing.interpolate import morph, slerp
from morphing.pictures import read_photo, square, to_tensor, to_uint8
from morphing.training import load_checkpoint

net, cfg = load_checkpoint("checkpoints/car-dog.pt")
car, dog = (to_tensor(square(read_photo(f)), cfg.data.image_size) for f in ("car.jpg", "dog.jpg"))
frames = to_uint8(morph(net, car, dog, steps=10))                           # (10, 64, 64, 3), RGB

(mu_car, mu_dog), _ = net.encode(torch.stack([car, dog]))                   # or by hand
halfway = net.decode(slerp(mu_car[None], mu_dog[None], torch.tensor([0.5])))
```

## Tests

```bash
uv run pytest                                               # drawn pictures and random weights, half a minute
```

## Layout

| Path | What it holds |
|---|---|
| `morphing/model.py` | encoder, reparameterisation, decoder |
| `morphing/losses.py` | squared error, KL divergence, warm-up of beta, perceptual distance |
| `morphing/interpolate.py` | `lerp`, `slerp`, `morph` |
| `morphing/data.py`, `morphing/pictures.py` | photos, balanced epochs, augmentation; pictures in and out |
| `morphing/training.py`, `morphing/config.py` | the loop, checkpoints, settings |
| `morphing/evaluate.py` | the scores |
| `docs/specification.md` | the plan this folder implements |
