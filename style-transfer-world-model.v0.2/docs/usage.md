# STWM v0.2: usage guide

How to install, get the data, train, stylise, evaluate and measure the entity tree. For what v0.2
is, how it works and why, read the [README](../README.md) first. Run every command from this folder
(`style-transfer-world-model.v0.2/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Data](#data) ·
[Training](#training-trainpy) · [Stylising](#stylising-stylizepy) · [Evaluating](#evaluating-evaluatepy) ·
[Measuring the entity tree](#measuring-the-entity-tree-groupingpy) ·
[Benchmarking](#benchmarking-benchmarkpy) · [Tests](#tests) · [Speed and memory](#speed-and-memory) ·
[Layout](#layout)

## Quick start

```bash
cd style-transfer-world-model.v0.2
uv sync --extra dev                          # PyTorch (CPU wheels), timm, OpenCV, scikit-learn, SciPy, the dashboard
cp .env.example .env                         # optional: a Hugging Face token (Setup, below)

# the same data as v0.1, in the shared ../datasets folder: skip these if v0.1 already downloaded it
uv run ../utils/scripts/get_davis.py         # 12 calm DAVIS clips -> ../datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py     # 600 public-domain paintings -> ../datasets/davis/train/paintings
uv run ../utils/scripts/get_davis.py --count 6 --out ../datasets/davis/test/videos --exclude ../datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py --count 12 --out ../datasets/davis/test/paintings --exclude ../datasets/davis/train/paintings

uv run scripts/train.py decoder              # or reuse v0.1's checkpoints/decoder.pt (Training)
uv run scripts/train.py affinity             # optional, a few minutes: the boundary predictor

uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
uv run scripts/evaluate.py                   # the gates, on the test set
```

Before downloading anything, `uv run scripts/train.py decoder --config configs/smoke.toml` runs the
decoder stage in two minutes on procedural data (random encoder weights: it proves the plumbing,
it learns nothing useful), and `uv run scripts/train.py affinity --config configs/smoke.toml` does
the same for the boundary predictor.

Every script prints its options with `--help`. The sections below are the same options, with notes.

## Setup

```bash
uv sync --extra dev        # PyTorch (CPU wheels), timm, OpenCV, scikit-learn, SciPy, the dashboard, pytest
cp .env.example .env       # optional, see below
```

The first `uv sync` also writes this folder's `uv.lock`. The shared code in [`../utils`](../../utils)
(`stwm_utils`) is installed as an editable package, so a change there is picked up at once.

With an NVIDIA GPU, delete the two `pytorch-cpu` lines under `[tool.uv.sources]` in
`pyproject.toml` first (PyPI's default wheels include CUDA), then pass `--device cuda` to the scripts
(`--set run.device=cuda` for training and evaluation). The entity steps run on the CPU either way.

The frozen encoder's weights (about 110 MB) are downloaded from the Hugging Face hub the first time
they are needed, then read from the local cache with no network request. Two optional settings,
read from `.env` (a variable already set in the shell wins over the file):

| Variable | What it does |
|---|---|
| `HF_TOKEN` | Hugging Face access token ([settings/tokens](https://huggingface.co/settings/tokens), "read" is enough). Used only when the weights are not cached yet; lifts the anonymous rate limit. |
| `HF_HUB_CACHE` | Where downloaded weights are kept (default `~/.cache/huggingface/hub`). |

**Dashboard.** Build the UI once (see [`../training-dashboard/README.md`](../../training-dashboard/README.md)),
then run `uv run trainboard serve --logdir runs` from this folder and open http://localhost:6006. To watch every version at once, use `uv run trainboard serve --root ..` instead: it shows the runs of
the whole repository, grouped by version, and picks up a new version's `runs/` without a restart.

## Data

Every version reads its data from the repository's [`datasets/`](../../datasets/README.md) folder
(`../datasets` from here), so v0.2 uses v0.1's files as they are: no copy, no link. The `davis`
dataset holds `train/{videos,paintings}` for training and validation, and `test/{videos,paintings}`
for `evaluate.py` only. The downloaders write there by default wherever they are run from.

The downloaders live in `../utils/scripts` and are shared by every version; their options are in
[v0.1's usage guide](../../style-transfer-world-model.v0.1/docs/usage.md#data-get_davispy-get_paintingspy).
One is new, for the grouping measurement:

```bash
uv run ../utils/scripts/get_bsds.py                        # the 100 BSDS500 validation images -> ../datasets/bsds/val
uv run ../utils/scripts/get_bsds.py --split test           # the 200 test images -> ../datasets/bsds/test
uv run ../utils/scripts/get_bsds.py --ids 101085 3096      # only these images
```

| Option | Default | What it does |
|---|---|---|
| `--split S` | `val` | `train`, `val` or `test` |
| `--ids ID ...` | every image of the split | download only these images (no listing request) |
| `--out DIR` | `../datasets/bsds/SPLIT` | where the `ID.jpg` and `ID.mat` files go |

Each image comes with a `.mat` file holding every annotator's segmentation. The files come from
the BSDS500 mirror on GitHub; the image list comes from GitHub's API (60 anonymous requests an hour
are plenty: one per split). The Berkeley Segmentation Dataset is for research use.

## Training: `train.py`

```bash
uv run scripts/train.py decoder                                   # the decoder D: the only stage STWM needs
uv run scripts/train.py affinity                                  # optional: the neighbour predictor P
uv run scripts/train.py affinity --decoder ../style-transfer-world-model.v0.1/checkpoints/decoder.pt
uv run scripts/train.py affinity --set affinity.steps=1000        # shorter
```

| Stage | What it trains | Needed? |
|---|---|---|
| `decoder` | D, from the frozen encoder's latents back to frames: the same stage as v0.1 | yes, unless a v0.1 checkpoint is reused |
| `affinity` | P, the neighbour predictor whose errors mark entity boundaries (0.15 M weights) | optional: without it the trees use plain latent distances |
| `dynamics` | P_dyn, the next-latent predictor | optional probe, as in v0.1 |
| `jepa` | the encoder from scratch, as a JEPA world model | fallback, as in v0.1 |

| Option | Default | What it does |
|---|---|---|
| `--config PATH` | `configs/stwm.toml` | the config; every key and its default is in `stwm/config.py` (`[entity]`, `[affinity]`) and `../utils/stwm_utils/config.py` (the rest) |
| `--set KEY=VALUE` | | override one config value (repeatable), e.g. `--set affinity.hidden=48` |
| `--resume PATH` | | continue from a `last.pt` of the same stage, in the same dashboard run |
| `--decoder PATH` | `checkpoints/decoder.pt` | `affinity` and `dynamics`: the decoder checkpoint whose encoder and latent statistics the stage reads |

**Reusing v0.1's decoder.** v0.2 changes nothing in the encoder or the decoder, so a decoder
trained with v0.1 works here as it is. Copy it (`mkdir -p checkpoints && cp
../style-transfer-world-model.v0.1/checkpoints/decoder.pt checkpoints/`) or pass `--ckpt` to the
scripts.

**The affinity stage** reads single frames and paintings from the training data, encodes them with
the decoder checkpoint's frozen encoder and its latent statistics, and trains P to guess each latent
cell's four neighbours. It logs the prediction error next to the error of copying the cell (the
starting point), and a gate: on held-out frames the copy error must be at least 1.1 times the
prediction error. It writes `checkpoints/affinity/RUN/last.pt` and copies it to
`checkpoints/affinity.pt`. The `[affinity]` section of the config:

| Key | Default | What it does |
|---|---|---|
| `hidden` | 96 | hidden width of each direction's network (0.15 M weights in all at 96) |
| `steps` | 3000 | training steps (about 5 minutes on a 4-core CPU) |
| `batch_clips` | 8 | frames per step |
| `lr`, `weight_decay`, `warmup` | 2e-3, 0.01, 100 | AdamW with a cosine schedule |
| `painting_ratio` | 0.3 | share of paintings among the frames |
| `eval_every`, `ckpt_every`, `val_clips` | 250, 1000, 8 | how often to check held-out data and save, and how much held-out data |

## Stylising: `stylize.py`

```bash
uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
uv run scripts/stylize.py --video ... --style ... --entities 12 --style-entities 6   # finer clip entities
uv run scripts/stylize.py --video ... --style ... --entities 1 --style-entities 1    # v0.1's single map
uv run scripts/stylize.py --video ... --style ... --max-gain 1.5                      # cap the noise gain
uv run scripts/stylize.py --video ... --style ... --colour-mode entity               # per-entity colour finish
uv run scripts/stylize.py --video ... --style ... --affinity checkpoints/affinity.pt # predictor-made boundaries
uv run scripts/stylize.py --video ... --style ... --sweep 0.3 0.6 0.9
```

| Input and output | Default | What it does |
|---|---|---|
| `--video PATH` | required | the video to stylise (any format OpenCV reads) |
| `--style PATH` | required | the style image |
| `--ckpt PATH` | `checkpoints/decoder.pt` | decoder checkpoint from `train.py decoder`; a v0.1 checkpoint works as it is |
| `--out DIR` | `outputs` | where the results go (below) |
| `--size PX` | 480 | short side of the processed video |
| `--style-size PX` | 512 | short side of the style image when it is encoded; 512 gives each painting entity enough latent cells for its statistics (v0.1 used 256) |
| `--max-frames N` | 240 | stylise at most the first N frames |

| Style strength | Default | What it does |
|---|---|---|
| `--alpha A` | 0.6 | position on the transport path: 0 = the input, 1 = the style's statistics |
| `--lam L` | | the same knob as the trade-off weight λ: alpha = λ / (1 + λ) |
| `--rho R` | | the same knob as the share of squared style distance to close: alpha = 1 − √(1 − ρ) |
| `--sweep A ...` | | several alphas, one output each, all on one contact sheet |
| `--colour B` | = alpha | strength of the Lab colour finish, 0 to 1 |

`--alpha`, `--lam`, `--rho` and `--sweep` are alternatives: give at most one.

| Entities | Default | What it does |
|---|---|---|
| `--entities K` | 8 | clip entities per window of frames; 0 = automatic (at the largest jump in merge cost); `--entities 1 --style-entities 1` is v0.1's single map, bit for bit |
| `--style-entities K` | 8 | painting entities; 0 = automatic |
| `--min-style-cells N` | 192 | painting entities smaller than N latent cells merge into their parent (192 cells is the fewest that give a full-rank 192-channel covariance) |
| `--window N` | 16 | frames per space-time tree |
| `--overlap N` | 4 | frames neighbouring windows share; their entities are matched there, so ids carry on |
| `--no-flow-links` | links on | build each window's tree without the optical-flow links between frames |
| `--walk-steps N` | 24 | random-walk steps that soften entity edges into memberships; 0 = hard edges |
| `--temporal G` | 0.8 | weight of the previous frame's memberships, carried along the flow; 0 = off |
| `--affinity PATH` | none | the neighbour predictor from `train.py affinity`: its errors mark boundaries in the trees and the walk |
| `--affinity-weight B` | 2.0 | how much a hard-to-predict boundary raises the cost of merging across it (β; 2 grouped best on BSDS500) |

| Transfer | Default | What it does |
|---|---|---|
| `--cov-blend L` | 1.0 | 1 = move each entity's mean only, with the clip's covariance map (v0.2a); 0 = full per-entity maps; in between, a blend |
| `--max-gain G` | 0 (no cap) | cap on how much the map may amplify small frame-to-frame changes (largest singular value of the path matrix); at least 1 |
| `--position-weight W` | 0 | share of the matching cost given to where entities sit in the frame, 0 to 1 |
| `--unbalanced U` | 0 | share of each painting entity that may stay unused, 0 to below 1 |
| `--colour-mode M` | `global` | `global`: one Lab colour map, as v0.1; `entity`: each entity's colours go toward the painting regions it was matched to |
| `--eps E` | 0.001 | added to the diagonal of every covariance before a map is fitted |

| Speed, memory, logging | Default | What it does |
|---|---|---|
| `--device DEV` | `cpu` | torch device for the encoder and decoder: `cpu`, `cuda`, `mps` |
| `--chunk N` | 2 | frames per encoder batch |
| `--cache-mb MB` | 1024 | keep the latents (float16) and encode once when they need at most this many MB; 0 = always encode twice |
| `--log-level L` | `INFO` | `DEBUG` adds the settings, per-step timings, entity sizes and the matching |

Every entity and transfer default comes from the `[entity]` section of the config, so a setting can
also be changed for good there. A few keys of that section have no command-line option:

| `[entity]` key | Default | What it does |
|---|---|---|
| `max_auto` | 16 | the most entities an automatic cut (`--entities 0`) may pick |
| `min_cells` | 0 (off) | clip entities smaller than this many cells per window merge into their parent |
| `fine_regions` | 512 | regions scikit-learn's Ward stops at before the exact top of the tree is built |
| `border` | 1 | cells at each frame edge left out of the trees and given their inner neighbour's entity: the encoder's zero padding makes them look alike in every frame, and left in they become an entity of their own, a ring around the frame |
| `cov_shrink` | 192 | τ: entity covariances are pulled toward the whole side's with weight n / (n + τ) |
| `guided_radius`, `guided_eps` | 8, 0.001 | the guided filter that snaps memberships to the frame's edges (per-entity colour finish) |

**What it writes**, in `--out`, named after the video, the style and the entity counts
(`VIDEO__STYLE__kK-KS`, so runs with different counts don't overwrite each other):

| File | What it is |
|---|---|
| `VIDEO__STYLE__kK-KS__a0.60.avi` | the stylised clip at that alpha (MJPG) |
| `VIDEO__STYLE__kK-KS__a0.60__side_by_side.avi` | input and output side by side |
| `VIDEO__STYLE__kK-KS__sheet.png` | contact sheet: a row of input frames, a row with the entities drawn over them (the painting's entities on the left), then one row per alpha |
| `VIDEO__STYLE__kK-KS__scores.json` | per alpha: flicker relative to the input (gate 1.3), colour distance closed, edges kept, the entity counts, how many cells keep their entity from frame to frame, the noise gain of each entity's map, the matching, the timings and every setting |

## Evaluating: `evaluate.py`

```bash
uv run scripts/evaluate.py                                   # test set: first 3 videos x first 3 paintings
uv run scripts/evaluate.py --max-videos 0 --max-styles 0     # every test video with every test painting
uv run scripts/evaluate.py --entities 1 --style-entities 1   # the same gates for v0.1's single map
uv run scripts/evaluate.py --max-gain 1.5 --colour-mode entity
```

The same check as v0.1's: every (video, style) pair is stylised and scored against the gates
(flicker at most 1.3 for the worst pair, edges kept at least 0.5, and, with two or more styles, each
output closest to its own style). The results go to the dashboard as a run tagged `evaluate`. The
data, model and speed options are v0.1's (`--videos`, `--styles`, `--max-videos`, `--max-styles`,
`--frames` 48, `--size` 256, `--ckpt`, `--config`, `--set`, `--alpha`, `--chunk`, `--cache-mb`);
every option of the Entities and Transfer tables above works here too.

## Measuring the entity tree: `grouping.py`

```bash
uv run ../utils/scripts/get_bsds.py                                          # once
uv run scripts/grouping.py                                                   # plain Ward on the latents
uv run scripts/grouping.py --affinity checkpoints/affinity.pt --betas 0 1 2  # with the predictor's boundaries
uv run scripts/grouping.py --features lab                                    # a colour-only tree, for reference
```

Does the tree group what people group? Every BSDS500 image is encoded, its tree is built the way
`stylize.py` builds a painting's, and it is cut at several entity counts. Each cut is scored with
segmentation covering against every annotator: for each human region, the best overlap
(intersection over union) with a tree region, weighted by the region's area, averaged over
annotators. It prints, for each β, ODS (the best single entity count for the whole set), OIS (the
best count per image) and best node (every human region matched to the best node anywhere in the
tree), and whether ODS passes the design's gate for the predictor, 0.56.

| Option | Default | What it does |
|---|---|---|
| `--bsds DIR` | `../datasets/bsds/val` | images and `.mat` files from `get_bsds.py` |
| `--max-images N` | 0 (all) | first N images |
| `--ckpt PATH` | `checkpoints/decoder.pt` | decoder checkpoint, for its encoder and latent statistics |
| `--features F` | `latent` | `latent`: the encoder's cells, as `stylize.py`; `lab`: the mean Lab colour of each 8 x 8 block |
| `--affinity PATH` | none | the neighbour predictor |
| `--betas B ...` | 0 1 2 with `--affinity`, else 0 | boundary weights to try (0 = plain Ward) |
| `--ks K ...` | 2 3 4 6 8 12 16 24 32 48 64 | entity counts to score |
| `--fine-regions N` | 512 | regions the fast first stage stops at before the exact top of the tree |
| `--out PATH` | `outputs/grouping.json` | every image's scores and the summary |

## Benchmarking: `benchmark.py`

The same MPI Sintel benchmark as v0.1 (protocol, scores and every shared option in
[v0.1's benchmark guide](../../style-transfer-world-model.v0.1/docs/benchmark.md)), with the
Entities and Transfer options of `stylize.py` added:

```bash
uv run ../utils/scripts/get_sintel.py
uv run ../utils/scripts/get_paintings.py --count 10 --out ../datasets/sintel/styles --exclude ../datasets/davis/train/paintings ../datasets/davis/test/paintings
uv run scripts/benchmark.py                                                        # v0.2 at 5 alphas, the anchors, AdaIN
uv run scripts/benchmark.py --entities 1 --style-entities 1 --out outputs/bench-single   # v0.1's single map
```

## Tests

```bash
uv run pytest                      # 33 tests, about 35 s on a CPU, synthetic data only
cd ../utils && uv run pytest       # the 36 tests of the shared code
```

They check, among the rest: that the two-stage tree equals scikit-learn's full Ward tree; that one
entity per side gives v0.1's output exactly; that the means-only fast path equals the general one;
the coupling's marginals; the gain cap; the walk, the flow carry and the guided filter; the affinity
stage; and every script end to end.

## Speed and memory

Measured on a 4-core cloud CPU at 480p (848 x 480), 32 frames, default settings (8 x 8 entities,
means only), on the two test clips:

| Step | Seconds per frame | |
|---|---|---|
| encode (E) | 0.17 to 0.23 | as v0.1 |
| optical flow (DIS, for the tree's links and the memberships' average) | 0.05 | |
| space-time tree (Ward, 16-frame windows) | 0.56 to 0.67 | the new cost: scikit-learn's Ward on about 100,000 cells per window |
| entity statistics | 0.01 | |
| memberships, transport and decode (D) | 0.25 to 0.27 | the walk and the mean shift add little to v0.1's decode |
| colour finish | 0.05 | global; the per-entity finish costs about 0.5 s per frame (guided filter at full resolution) |
| **total** | **1.1 to 1.3** | v0.1 on the same machine: about 0.5 |

Memory grows with the window: a 16-frame window at 480p holds about 100,000 cells of 192 channels
for the tree (about 80 MB in float32, plus scikit-learn's working copy). The rest is v0.1's.
`--window 8` halves the tree's memory and time per window. The affinity stage needs under 1 GB of
RAM and about 10 steps per second on 2 threads.

## Layout

```
configs/      stwm.toml (default), smoke.toml (2-minute synthetic check), jepa_scratch.toml (fallback)
scripts/      train.py, stylize.py, evaluate.py, benchmark.py, grouping.py
docs/         usage.md (this guide), images/ (the README's figures)
tests/        tree, mixture transport, memberships, pipeline (incl. v0.1 equality), affinity,
              options, scripts end to end
stwm/
  config.py         v0.2's config: the shared sections plus [entity] and [affinity]
  tree.py           grid and space-time graphs, the two-stage Ward tree, cuts, windows and their linking
  mixture.py        per-entity statistics, the MW2 coupling, one affine map per clip entity, moving the latents
  memberships.py    the random walk, the carry along the flow, the guided filter
  affinity.py       the neighbour predictor P and its training stage
  entity_colour.py  the per-entity Lab colour finish
  draw.py           entity overlays for the contact sheet
  options.py        the entity command-line options every script shares
  pipeline.py       the STWM class: a checkpoint in, a stylised clip out, in two passes
```

Everything else (encoder, decoder, transport formula, colour finish, flow, data, scores, training
stages, benchmark) is the shared package [`../utils`](../../utils) (`stwm_utils`).

Generated folders (git-ignored): `cache/`, `checkpoints/`, `runs/`, `outputs/`. The data is in
`../datasets/`, shared with every other version.
