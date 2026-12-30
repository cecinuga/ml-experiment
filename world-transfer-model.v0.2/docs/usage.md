# World Transfer Model v0.2: usage guide

How to get the photos, train one of the three sizes, watch the training in MLflow, send a photo to another world and check
the claims. For what the model is, why it is built this way and what came out, read the [README](../README.md) first. Run
every command from this folder (`world-transfer-model.v0.2/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Toy, medium, big](#toy-medium-big) ·
[The photos](#the-photos-get_datasetpy) · [Training](#training-trainpy) · [MLflow](#watching-it-in-mlflow) ·
[The world store](#the-world-store-build_worldspy) · [Inference](#inference-inferpy) ·
[Checking the claims](#checking-the-claims-evaluatepy) · [Speed](#speed) · [Tests](#tests) · [Layout](#layout)

## Quick start

```bash
cd world-transfer-model.v0.2
uv sync --extra dev                                         # PyTorch (CPU wheels), torchvision, MLflow, OpenCV, pytest
uv run scripts/get_dataset.py toy                           # 1,154 photos to train on, sorted by world
uv run scripts/train.py --config configs/toy.toml           # writes checkpoints/wtm-seed0.pt
uv run scripts/build_worlds.py checkpoints/wtm-seed0.pt     # the world store: one file per world
uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --prompt "a sunny day by the ocean"
```

The last command writes `outputs/infer.png`: the photo, the entities that were chosen for it, the result, and the same
entities pasted without a network.

## Setup

`uv sync --extra dev` creates the environment. Configs, building blocks, the learning-rate schedule and the MLflow record
come from [`../utils`](../../utils) (`stwm_utils`), installed as an editable package. On a machine with an NVIDIA GPU,
replace the CPU wheels: remove the two `tool.uv` entries about `pytorch-cpu` in `pyproject.toml` and sync again. The GPU
path is written but was never run, because no GPU was at hand.

The first training downloads the pretrained networks into `pretrained/`, 24 MB, and checks their hashes.

| Variable | What it does |
|---|---|
| `MLFLOW_TRACKING_URI` | where runs are recorded; default: the repository's own `../mlruns/mlflow.db` |

## Toy, medium, big

The three sizes are three files in [`configs/`](../configs), and `get_dataset.py` knows the same three names.

| | `toy` | `medium` | `big` |
|---|---:|---:|---:|
| photos to train on, of 6 worlds | 1,154 | about 5,400 | about 12,000 |
| pixels of a scene, of a cut-out | 256, 128 | 256, 128 | 384, 128 |
| channels × blocks | 96 × 8 | 160 × 10 | 256 × 16 |
| trained weights | 461,585 | 1,573,777 | 6,379,537 |
| steps × entities in a step | 1,000 × 32 | 10,000 × 64 | 60,000 × 48 |
| memory while training | 2.9 GB | about 8 GB | about 11 GB |
| time on 4 CPU cores | 11 minutes | about 4 hours | about 4 days: use a GPU |

Start with the toy. It is there to say whether the architecture works. The other two change sizes and nothing else.
`configs/smoke.toml` is a fourth one that trains for 4 steps, to see that everything runs.

## The photos: `get_dataset.py`

```bash
uv run scripts/get_dataset.py toy                               # or medium, or big
uv run scripts/get_dataset.py medium                            # after toy: only what is missing is downloaded
uv run scripts/get_dataset.py toy --check                       # only say what is there
uv run scripts/get_dataset.py --sheet outputs/dataset.jpg       # look at it: random photos of each world
uv run scripts/get_dataset.py --raw ../world-transfer-model/dataset/raw     # labels that are already on the disk
```

| Option | Default | What it does |
|---|---|---|
| `size` | `toy` | how many photos per world: 200, 1,000 or all there are. The 759 test photos are the same for every size |
| `--worlds FILE` | `../world-transfer-model/configs/worlds.toml` | which worlds to look for, and by what words and regions |
| `--out DIR` | `dataset` | where `train/`, `val/` and `test/` go |
| `--raw DIR` | `dataset/raw` | where the label archives are kept, 2.4 GB |
| `--threads N` | `32` | parallel downloads |
| `--check` | | say what is there and what is missing, download nothing |
| `--sheet FILE` | | draw examples into a picture |

A stopped run goes on where it was. The photos come from COCO 2017, the outlines from its panoptic labels and from LVIS,
and the sorting into worlds from `../world-transfer-model`, whose
[dataset page](../../world-transfer-model/docs/dataset.md) explains all of it, licences included. If you already have the
photos of that folder, you can train on them without a download: `--set 'data.dir="../world-transfer-model/dataset"'`.

**Photos of your own** need the same three things: the picture, a map that says which pixel belongs to which entity, and
one line in `scenes.jsonl` with the names. The names only show up in printouts, so `"thing"` will do.

## Training: `train.py`

```bash
uv run scripts/train.py --config configs/toy.toml                               # seed 0
uv run scripts/train.py --config configs/toy.toml --set run.seed=1              # the second seed of the README
uv run scripts/train.py --config configs/toy.toml --set transfer.w_light=0      # without the lighting loss
uv run scripts/train.py --config configs/toy.toml --set transfer.w_pose=0       # without the pose loss
uv run scripts/train.py --config configs/toy.toml --set transfer.w_keep=0       # free to change outlines
uv run scripts/train.py --config configs/toy.toml --set model.align=false       # pose only by the network, not by geometry
uv run scripts/train.py --config configs/smoke.toml                             # seconds: does everything run?
```

The first run looks at every photo once with the frozen networks and keeps the answers in `cache/`. Every setting is a
field of [`wtm/config.py`](../wtm/config.py), with its comment. The ones worth playing with:

| Setting | Toy | What it does |
|---|---|---|
| `transfer.w_light`, `transfer.w_pose` | `0.1`, `0.1` | the document's λ_l and λ_p |
| `transfer.w_keep` | `0.2` | holds an outline while the light and the pose are judged. With `0` the network fakes poses with paint beside the object |
| `transfer.pool` | `150` | batches that are made, then used again. `0` makes every batch new: better, and right for a GPU |
| `transfer.damage` | `0.5` | share of the entities that lose a piece and have to be completed |
| `model.width`, `model.blocks` | `96`, `8` | the size of the trained network |
| `model.align` | `true` | turn and mirror a reference into the pose of the input before the network sees it |
| `model.scene_weight`, `model.height_weight` | `0.5`, `0.5` | how much the surroundings and the height in the picture say about a purpose, against the looks |
| `data.min_side` | `0.1` | the document's threshold for entities inside entities: below this share of the picture an object is not an entity |
| `data.crop_side`, `data.scene_side` | `128`, `256` | pixels of a cut-out and of a scene |
| `run.precision` | `auto` | `auto` computes in bfloat16 where the hardware can (GPUs, CPUs with AMX), else in float32 |

## Watching it in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///../mlruns/mlflow.db      # http://127.0.0.1:5000
```

Open the experiment `world-transfer-model-v0.2`. The description of a run says what is trained, its tags how far it is and
when it will be done.

| Metric | What it says |
|---|---|
| `val/colour` | error of the colours of rebuilt entities, 0 to 1, on photos that are never trained on |
| `val/shape` | error of their transparency, per cell of the entity |
| `val/light` | entities in another one's place: distance to the light of that place, in natural logarithms |
| `val/pose` | the same for the pose |
| `val/keep` | how much of an outline changes in another one's place. If it rises while `val/pose` falls, the pose is faked |
| `train/...` | the five terms on the training batches. If they fall and `val/` rises, use more photos or a larger pool |
| `closed_form/purpose_agreement` | how well surroundings explain looks, 0 to 1: the first canonical correlation |

## The world store: `build_worlds.py`

```bash
uv run scripts/build_worlds.py checkpoints/wtm-seed0.pt                   # one file per world of dataset/train
uv run scripts/build_worlds.py checkpoints/wtm-seed0.pt --split test      # adds harbour and snow, never trained on
```

| Option | Default | What it does |
|---|---|---|
| `--split` | `train` | which photos to take the worlds from |
| `--entities N` | `400` | references to keep per world |
| `--data DIR` | that of the checkpoint | another dataset |
| `--out DIR` | `worlds` | where the files go |

A new world needs photos and no training. Delete a file to forget a world.

## Inference: `infer.py`

```bash
uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --world forest                 # by name
uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --prompt "cows on a meadow"    # by words
uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --like holiday.jpg             # by a picture
uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --world farm --beta 0          # every entity on its own
uv run scripts/infer.py checkpoints/wtm-seed0.pt --photo 3 --recompose latent             # put together before decoding
```

| Option | Default | What it does |
|---|---|---|
| `--split`, `--photo N` | `test`, `0` | the input: the N-th photo of a folder of the dataset |
| `--world`, `--prompt`, `--like` | the least similar world | the reference world, by name, by words or by a picture |
| `--worlds DIR` | `worlds` | the world store |
| `--k K` | `8` | candidates per entity |
| `--beta B` | `0.2` | the document's β: how much relations count against single matches. `0` matches everything alone |
| `--beam N` | `32` | width of the search for the best combination. `1` is greedy |
| `--recompose` | `pixels` | `latent` puts the entities together before decoding them, as the document says: faster, with softer outlines |
| `--out FILE` | `outputs/infer.png` | the picture to write |

It prints how well each world fits the prompt, and for every entity what was chosen and what else was on the list.

## Checking the claims: `evaluate.py`

```bash
uv run scripts/evaluate.py checkpoints/wtm-seed0.pt                                       # all claims, on validation photos
uv run scripts/evaluate.py checkpoints/wtm-seed*.pt --only rebuild obey --scenes 48       # compare networks
uv run scripts/evaluate.py checkpoints/wtm-seed*.pt --split test --out outputs/test.json  # the numbers of the README
```

| Option | Default | What it does |
|---|---|---|
| `--only CLAIM ...` | all | some of `matching`, `selection`, `prompts`, `rebuild`, `obey`, `speed` |
| `--split` | `val` | `test` is for the end: nothing should be tuned on it |
| `--scenes N` | `24` | how many scenes to draw for `rebuild` and `obey`, evenly spread over the worlds. `-1` = all |
| `--threads N` | all cores | CPU threads |
| `--out FILE` | | also write the numbers as JSON |

`matching`, `selection` and `prompts` do not depend on the training: they judge the closed-form parts.

## Speed

Medians on 4 cores of a virtual server's CPU (Intel, with AMX), nothing else running:

| | toy | toy, `float32` | medium | big |
|---|---:|---:|---:|---:|
| a new batch, frozen encoder included | 0.74 s | 2.62 s | 1.24 s | 2.23 s |
| a training step on a batch that is kept | 0.57 s | 1.18 s | 1.28 s | 3.65 s |

What makes the training fast, in the order of what it brings:

- **Batches are kept** (`transfer.pool`). What the frozen encoder says about a batch never changes, and making one costs more
  than a step.
- **bfloat16** where the CPU has AMX instructions, or on a GPU (`run.precision`): two to three times faster. All
  results in the README were trained that way.
- **A window for each entity.** A lamp is drawn in 64 × 64 pixels, not in the whole scene. Entities with windows of one size
  go through the networks together.
- **A piece is decoded, not the entity.** Colours and light are compared on 64 × 64 pixels, somewhere else every time.
- **Plain 3 × 3 convolutions.** The backward pass of a depthwise 7 × 7 took 7 to 28 times longer on this CPU.
- **The cache** (`data.cache_dir`): the frozen networks see every photo once. It is read through memory maps.

A photo with 6 entities takes 0.22 s from its entities to the picture, and 0.14 s with `--recompose latent`.

## Tests

```bash
uv run pytest                       # 89 tests, 20 seconds
```

They draw their own tiny photos, need no download, and replace the pretrained autoencoder by a simple one.

## Layout

| Path | What it holds |
|---|---|
| `wtm/entities.py`, `light.py`, `pose.py`, `purpose.py` | the InvariantEncoder, all in closed form |
| `wtm/pretrained.py` | the frozen networks: TransformEncoder, Decoder, and the looks of things |
| `wtm/nets.py` | the World Transfer Model, the only trained part |
| `wtm/losses.py`, `training.py` | self-reconstruction, the lighting and the pose loss, and the training loop |
| `wtm/store.py`, `matching.py` | the world store, prompts, top-k and the joint selection |
| `wtm/compose.py`, `pipeline.py` | geometry, recomposition, and inference from start to end |
| `wtm/data.py` | photos cut into entities, and the cache |
| `wtm/evaluate.py` | one measurement for each claim |
| `scripts/`, `configs/`, `tests/` | commands, the sizes, tests |
