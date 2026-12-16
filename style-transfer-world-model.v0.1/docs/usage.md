# STWM: usage guide

How to install, get the data, train, stylise and evaluate. For what STWM is, how it works and why,
read the [README](../README.md) first. Run every command from the STWM folder
(`style-transfer-world-model.v0.1/`).

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [Data](#data-get_davispy-get_paintingspy) ·
[Training](#training-trainpy) · [Stylising](#stylising-stylizepy) ·
[Bands × alpha grid](#bands--alpha-grid-scriptsfactorrial-bands-alpha-evaluationsh) ·
[Seeing the bands on one image](#seeing-the-bands-on-one-image-inspect_bandspy) ·
[Evaluating](#evaluating-evaluatepy) ·
[Benchmarking against published methods](#benchmarking-against-published-methods-benchmarkpy) ·
[Tests](#tests) ·
[Reproducing the published run](#reproducing-the-published-run) ·
[Speed and memory, in detail](#speed-and-memory-in-detail) · [Layout](#layout)


## Quick start

```bash
cd style-transfer-world-model.v0.1
uv sync --extra dev                          # PyTorch (CPU wheels), timm, OpenCV, the dashboard
cp .env.example .env                         # optional: a Hugging Face token (Setup, below)

# training data, then a test set that training never sees (--exclude skips what ../datasets/davis/train already has)
uv run ../utils/scripts/get_davis.py         # 12 calm DAVIS clips -> ../datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py     # 600 public-domain paintings -> ../datasets/davis/train/paintings
uv run ../utils/scripts/get_davis.py --count 6 --out ../datasets/davis/test/videos --exclude ../datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py --count 12 --out ../datasets/davis/test/paintings --exclude ../datasets/davis/train/paintings

uv run trainboard serve --logdir runs        # the dashboard, in a second terminal -> http://localhost:6006
                                             # (--root .. instead: every version's runs)
uv run scripts/train.py decoder              # the only training STWM needs (8 to 11 h on a 4-core CPU)

uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
uv run scripts/evaluate.py                   # the gates, on the test set
```

Before downloading anything, `uv run scripts/train.py decoder --config configs/smoke.toml` runs the
whole path in two minutes on procedural data (random encoder weights: it proves the plumbing and
fills the dashboard, it learns nothing useful).

Every script prints its options with `--help`. The sections below are the same options, with notes.

## Setup

```bash
uv sync --extra dev        # PyTorch (CPU wheels), timm, OpenCV, the dashboard, pytest
cp .env.example .env       # optional, see below
```

With an NVIDIA GPU, delete the two `pytorch-cpu` lines under `[tool.uv.sources]` in
`pyproject.toml` first (PyPI's default wheels include CUDA), then pass `--device cuda` to the scripts
(`--set run.device=cuda` for training and evaluation).

The frozen encoder's weights (about 110 MB) are downloaded from the Hugging Face hub the first
time they are needed, then read from the local cache with no network request (`stwm_utils/hub.py` in `../utils`).
Two optional settings, read from `.env` (a variable already set in the shell wins over the file):

| Variable | What it does |
|---|---|
| `HF_TOKEN` | Hugging Face access token ([settings/tokens](https://huggingface.co/settings/tokens), "read" is enough). Used only when the weights are not cached yet; lifts the anonymous rate limit. |
| `HF_HUB_CACHE` | Where downloaded weights are kept (default `~/.cache/huggingface/hub`). |

**Dashboard.** Build the UI once (see [`../training-dashboard/README.md`](../../training-dashboard/README.md)),
then run `uv run trainboard serve --logdir runs` **from this folder** and open http://localhost:6006. To watch every version at once, use `uv run trainboard serve --root ..` instead: it shows the runs of
the whole repository, grouped by version, and picks up a new version's `runs/` without a restart.
`uv run` uses the nearest `pyproject.toml` up the tree, and this folder's is the one that installs
the dashboard with PyTorch.

## Data: `get_davis.py`, `get_paintings.py`

The data lives outside this folder, in the repository's [`datasets/`](../../datasets/README.md)
folder (`../datasets` from here), so every STWM version reads the same files and nothing is downloaded
twice. This version's clips and paintings are the `davis` dataset. It comes in parts, and no clip or
painting is in more than one of them:

```
../datasets/davis/train/videos       training (data.video_dirs, data.painting_dirs); train.py holds out
../datasets/davis/train/paintings    the last 2 videos and 10% of the paintings as validation, which
                                     picks the best checkpoint
../datasets/davis/test/videos        test set (data.test_video_dirs, data.test_painting_dirs): only
../datasets/davis/test/paintings     evaluate.py reads it, so its scores are on unseen material
```

The downloaders write there by default wherever they are run from; a folder given with `--out` or
`--exclude` is relative to where you run them, as every path on the command line is.

```bash
uv run ../utils/scripts/get_davis.py                    # 12 calm DAVIS 2017 clips -> ../datasets/davis/train/videos
uv run ../utils/scripts/get_davis.py --count 40         # 40 clips: the 12 calm ones first, then A to Z (90 in total)
uv run ../utils/scripts/get_paintings.py --count 600    # public-domain paintings -> ../datasets/davis/train/paintings
uv run ../utils/scripts/get_davis.py --count 6 --out ../datasets/davis/test/videos --exclude ../datasets/davis/train/videos            # test set
uv run ../utils/scripts/get_paintings.py --count 12 --out ../datasets/davis/test/paintings --exclude ../datasets/davis/train/paintings
uv run ../utils/scripts/get_davis.py --list             # the names of all clips
uv run ../utils/scripts/get_davis.py --split all --count 150   # all 150 clips of DAVIS 2017, from its three zips
```

| `get_davis.py` | Default | What it does |
|---|---|---|
| `--sequences NAME ...` | the 12 calm clips | clips by name, as `--list` prints them |
| `--count N` | | how many clips `--out` should hold; clips already there count, so a larger N only adds the difference |
| `--exclude DIR ...` | | skip every clip already in these folders, e.g. `../datasets/davis/train/videos` when building the test set |
| `--list` | | print the names of all clips and exit |
| `--out DIR` | `../datasets/davis/train/videos` | where the clips go |
| `--quality Q` | 95 | JPEG quality of each stored frame |
| `--split NAME ...` | `trainval` | the DAVIS 2017 zips to take clips from: `trainval` (90 clips), `test-dev` (30), `test-challenge` (30), or `all` |
| `--url URL ...` | | zips to read instead of the official ones `--split` names |
| `--cache DIR` | `../datasets/davis/zip` | where the whole zip goes if the server does not do range requests |

DAVIS 2017 ships three zips of 300 to 800 MB, one per split. The script reads it in place with HTTP range requests
and fetches only the clips asked for, a few MB each; without range support it downloads the zip
once into `--cache`. Clips are stored as MJPG `.avi`, one JPEG per frame: an mp4 codec's artefacts
change from frame to frame, a flicker of their own that the evaluation would count. DAVIS is for
research use.

| `get_paintings.py` | Default | What it does |
|---|---|---|
| `--count N` | 600 | how many paintings `--out` should hold (existing ones count) |
| `--exclude DIR ...` | | skip every painting already in these folders, e.g. `../datasets/davis/train/paintings` when building the test set |
| `--out DIR` | `../datasets/davis/train/paintings` | where they go, with `SOURCES.csv` (title, artist, id of every image) |
| `--width PX` | 843 | image width; 843 is the size the museum caches, so it is the fastest |
| `--delay S` | 1.0 | seconds between requests; the API asks for at least 1 |

The design wants a few hundred to two thousand paintings: the decoder must learn to draw painted
textures, and validation needs held-out styles. The script takes only works the Art Institute of
Chicago's API marks public domain (CC0 images) and of type "Painting". Any folder of images works
just as well: drop your own into `../datasets/davis/train/paintings`.

## Training: `train.py`

```bash
uv run scripts/train.py decoder                                    # STWM's only training stage
uv run scripts/train.py decoder --resume checkpoints/decoder/RUN/last.pt
uv run scripts/train.py decoder --config configs/smoke.toml        # two-minute check on synthetic data
uv run scripts/train.py decoder --set decoder.batch_clips=4        # half the memory
```

| Stage | What it trains | Needed? |
|---|---|---|
| `decoder` | D, from the frozen encoder's latents back to frames | yes: the only training STWM needs |
| `dynamics` | P_dyn, the next-latent predictor | optional: a probe of how predictable the latent is |
| `jepa` | the encoder from scratch, as a JEPA world model | fallback, only if the frozen encoder fails the decoder's gates |

| Option | Default | What it does |
|---|---|---|
| `--config PATH` | `configs/stwm.toml` | the config; every key and its default is in `stwm_utils/config.py` (in `../utils`) |
| `--set KEY=VALUE` | | override one config value (repeatable), e.g. `--set decoder.lr=5e-4` |
| `--resume PATH` | | continue from a `last.pt` of the same stage, in the same dashboard run |
| `--decoder PATH` | `checkpoints/decoder.pt` | `dynamics` only: reuse this decoder's latent statistics |

Every stage writes `checkpoints/STAGE/RUN/last.pt` (and `best.pt` for the decoder), and
`checkpoints/decoder.pt` is always the best decoder so far: the default `--ckpt` of the other
scripts. Configs: `stwm.toml` (default), `smoke.toml` (two-minute check, random encoder weights:
it proves the plumbing and fills the dashboard, it learns nothing useful), `jepa_scratch.toml`
(the fallback).

## Stylising: `stylize.py`

```bash
uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
uv run scripts/stylize.py --video ... --style ... --alpha 0.8                  # stronger style
uv run scripts/stylize.py --video ... --style ... --sweep 0 0.25 0.5 0.75 1    # contact sheet of the knob
uv run scripts/stylize.py --video ... --style ... --bands 0 2 8                # multi-band: one map per blur band
uv run scripts/stylize.py --video ... --style ... --log-level DEBUG            # timings, sizes, per-band numbers
```

| Input and output | Default | What it does |
|---|---|---|
| `--video PATH` | required | the video to stylise (any format OpenCV reads) |
| `--style PATH` | required | the style image |
| `--ckpt PATH` | `checkpoints/decoder.pt` | decoder checkpoint from `train.py decoder` |
| `--out DIR` | `outputs` | where the results go (below) |
| `--size PX` | 480 | short side of the processed video |
| `--style-size PX` | 256 | short side of the style image when it is encoded |
| `--max-frames N` | 240 | stylise at most the first N frames |

| Style strength | Default | What it does |
|---|---|---|
| `--alpha A` | 0.6 | position on the transport path: 0 = the input, 1 = the style's statistics |
| `--lam L` | | the same knob as the trade-off weight λ of $L_v + \lambda L_s$: alpha = λ / (1 + λ) |
| `--rho R` | | the same knob as the share of squared style distance to close: alpha = 1 − √(1 − ρ) |
| `--sweep A ...` | | several alphas, one output each, all on one contact sheet |
| `--colour B` | = alpha | strength of the Lab colour finish, 0 to 1 |

`--alpha`, `--lam`, `--rho` and `--sweep` are alternatives: give at most one.

| Transfer | Default | What it does |
|---|---|---|
| `--bands SIGMA ...` | no split | multi-band transfer: each SIGMA is a blur in pixels and makes one band, with its own transport map ([how it works](../README.md#an-experiment-multi-band-transfer)). Start with 0 to stylise the finest detail too; without 0, detail finer than the first SIGMA is kept from the input. `--bands 0` is the same as no split. |
| `--eps E` | 0.001 | added to the diagonal of every covariance before the map is fitted, so near-zero directions are not amplified |

| Speed, memory, logging | Default | What it does |
|---|---|---|
| `--device DEV` | `cpu` | torch device: `cpu`, `cuda`, `mps` |
| `--chunk N` | 2 | frames per encoder batch; more costs memory and is rarely faster on a CPU |
| `--cache-mb MB` | 1024 | keep the latents (float16) and encode once when they need at most this many MB; 0 = always encode twice |
| `--log-level L` | `INFO` | `DEBUG` adds the settings, per-step timings, file sizes and per-band numbers |

**What it writes**, in `--out`, named after the video and the style (`VIDEO__STYLE`, plus
`__b0-2-8` when `--bands` is given, so runs with different bands don't overwrite each other):

| File | What it is |
|---|---|
| `VIDEO__STYLE__a0.60.avi` | the stylised clip at that alpha (MJPG: no codec flicker) |
| `VIDEO__STYLE__a0.60__side_by_side.avi` | input and output side by side |
| `VIDEO__STYLE__sheet.png` | contact sheet: the style on the left, then a row for the input and one per alpha |
| `VIDEO__STYLE__scores.json` | per alpha: flicker relative to the input (gate 1.3), colour distance to the style closed, edges kept, the latent W2 (per band too) |

The same three scores are logged after each alpha, with a warning when flicker is above the gate.

## Bands × alpha grid: `.scripts/factorrial-bands-alpha-evaluation.sh`

Runs `stylize.py` once for every pair of a `--bands` setting and an `--alpha` listed in a JSON
file (a full factorial design), on one video and one painting, then puts every pair's scores in
one table. It is the quickest way to test the multi-band hypothesis by eye and by number: the `[0]`
row is the single-map baseline, the other rows are the splits to compare with it.

```bash
.scripts/factorrial-bands-alpha-evaluation.sh --out outputs/factorial .scripts/factorrial-bands-alpha-evaluation.json \
    ../datasets/davis/test/videos/davis-paragliding.avi ../datasets/davis/test/paintings/aic-25749.jpg
.scripts/factorrial-bands-alpha-evaluation.sh --out ... SETTINGS VIDEO PAINTING --dry-run    # print the commands, run nothing
.scripts/factorrial-bands-alpha-evaluation.sh --out ... SETTINGS VIDEO PAINTING --resume     # skip the pairs already done
.scripts/factorrial-bands-alpha-evaluation.sh --out ... SETTINGS VIDEO PAINTING -- --max-frames 120 --device cuda
```

The settings file (the example, `.scripts/factorrial-bands-alpha-evaluation.json`, is 3 × 3 = 9 runs):

```json
{"bands": [[0], [0, 2, 8], [0, 4, 16]], "alpha": [0.3, 0.6, 0.9]}
```

| Argument | Default | What it does |
|---|---|---|
| `SETTINGS` | required | JSON with exactly two keys: `bands`, a list of SIGMA lists (each one `--bands` setting; `[0]` = no split), and `alpha`, a list of alphas. Checked before the first run, so a typo fails at once |
| `VIDEO` | required | the video to stylise (`stylize.py --video`) |
| `PAINTING` | required | the style image (`stylize.py --style`) |
| `--out DIR` | required | where the results go (below) |
| `--python CMD` | `uv run --project` this folder | the command that runs `stylize.py`, e.g. `--python .venv/bin/python` |
| `--resume` | off | skip a pair whose scores file is already in its folder, e.g. after Ctrl-C |
| `--dry-run` | off | print the `stylize.py` commands and exit |
| `-- OPTION ...` | | passed to every `stylize.py` run: `--ckpt`, `--size`, `--max-frames`, `--device`, `--colour`, `--eps` ... (not the ones the grid sets: `--video`, `--style`, `--out`, `--bands`, `--alpha`, `--lam`, `--rho`, `--sweep`) |

Run it from this folder, like the other scripts: relative paths, `stylize.py`'s default `--ckpt`
included, are read from the current folder. A run that fails is reported and the grid goes on; the
script exits with 1 at the end if any did.

**What it writes**, in `--out`:

| File | What it is |
|---|---|
| `bands-0-2-8__alpha-0.6/` | one folder per pair, named after it: `stylize.py`'s clip, side-by-side clip, contact sheet and scores, plus `stylize.log` |
| `summary.csv` | one row per pair: flicker, edges kept, colour distance closed, latent W2 (and per band), whether both gates pass (flicker ≤ 1.3, edges ≥ 0.5) |
| `settings.json` | a copy of the settings file, so the folder says what was run |

The same table is printed at the end. Cost: every pair is a full `stylize.py` run (model load,
video read, two passes), and every SIGMA is one more encoder pass per frame, so `[0, 2, 8]` costs
about three times `[0]`; `-- --max-frames 60` keeps a first look short.

## Seeing the bands on one image: `inspect_bands.py`

Shows what `--bands` does on a single frame: what each band contains, what each band's map
changes, and several settings side by side, each against the single-map transfer. It decodes one
frame, so a first look takes seconds instead of a full `stylize.py` run.

```bash
uv run scripts/inspect_bands.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
uv run scripts/inspect_bands.py --image photo.jpg --style painting.jpg --bands 0 2 8
uv run scripts/inspect_bands.py --video ... --style ... --bands 0 2 8 --bands 0 4 16 --alpha 0.3 0.6 0.9
uv run scripts/inspect_bands.py --video ... --style ... --frame 60 --fit-frames 240   # maps fitted like stylize.py
```

| Input and output | Default | What it does |
|---|---|---|
| `--video PATH` / `--image PATH` | one is required | take one frame of a video, or use a still image |
| `--style PATH` | required | the style image |
| `--frame N` | 0 | with `--video`: the frame to show |
| `--fit-frames N` | the shown frame alone | with `--video`: fit the clip's maps on its first N frames, as `stylize.py --max-frames N` does; one more encoder pass per frame and SIGMA |
| `--ckpt PATH` | `checkpoints/decoder.pt` | decoder checkpoint |
| `--out DIR` | `outputs/bands` | where the figures go (below) |
| `--size PX`, `--style-size PX` | 480, 256 | as in `stylize.py`; keep them equal to its values, since a SIGMA is in pixels of these sizes |
| `--tile PX` | 240 | height of each panel in the figures |

| Transfer | Default | What it does |
|---|---|---|
| `--bands SIGMA ...` | `0 2 8` | one `stylize.py --bands` setting; repeat the option to compare several. The no-split transfer is always added as the reference |
| `--alpha A ...` | 0.6 | one or more style strengths |
| `--colour B` | 0 | Lab colour finish, applied to every output. Off by default, so the pictures show only what the latent maps change |
| `--eps E` | 0.001 | as in `stylize.py` |
| `--device`, `--chunk`, `--log-level` | `cpu`, 2, `INFO` | as in `stylize.py` |

**What it writes**, in `--out`, named `IMAGE__STYLE` (`VIDEO__fN__STYLE` for a video frame):

| File | What it is |
|---|---|
| `...__b0-2-8__bands.png` | the split. Columns: the bands, fine to coarse. Rows 1-2: frame and painting in pixels (difference of two blurs, grey = 0; the base is the blurred image). Rows 3-4: frame and painting in the latent, the per-cell spread of each band (one heat scale per column, so frame and painting compare) |
| `...__b0-2-8__a0.60__effect.png` | what each band's map does. Top: the decoder's own rendering at α = 0, then the output with only one band moved, then all bands moved (what `stylize.py` gives). Bottom: \|change\| from α = 0, one heat scale for the figure |
| `...__compare.png` | per alpha: no split and every setting side by side, then \|difference from no split\| |
| `...__inspect.json` | the numbers in the captions: per band the pixel and latent spread of frame and painting, the latent W2, the mean change per band; per setting the mean difference from no split |

The latent changes of the bands add up (each map is affine and the bands are summed), so the
"only one band" columns split the "all bands" change into its parts, up to the decoder's own
non-linearity. With the default `--fit-frames`, the "all bands" picture is exactly what `stylize.py`
gives for that frame as a one-frame clip (tested); fitted on more frames it is the clip's map
applied to this frame, decoded as a still.

## Evaluating: `evaluate.py`

```bash
uv run scripts/evaluate.py                                   # test set: first 3 videos x first 3 paintings
uv run scripts/evaluate.py --max-videos 0 --max-styles 0     # every test video with every test painting
uv run scripts/evaluate.py --videos ../datasets/davis/test/videos/davis-parkour.avi --styles ../datasets/davis/test/paintings
uv run scripts/evaluate.py --bands 0 2 8                     # the same gates with the multi-band transfer
```

Every (video, style) pair is stylised and scored against the [gates](../README.md#what-works-and-what-does-not-yet):
flicker, edges kept and, with two or more styles, the reference swap. The results go to the
dashboard as a run tagged `evaluate`: one step per pair, the gates, and an image grid per video.
If the test set is empty, it falls back to the validation split of the training data, and says so.

| Option | Default | What it does |
|---|---|---|
| `--videos PATH ...` | the test set, `../datasets/davis/test/videos` | video files or folders |
| `--styles PATH ...` | the test set, `../datasets/davis/test/paintings` | style images or folders |
| `--max-videos N`, `--max-styles N` | 3, 3 | use the first N; 0 = all |
| `--frames N` | 48 | frames per video |
| `--size PX` | 256 | short side of the evaluated frames |
| `--ckpt PATH` | `checkpoints/decoder.pt` | decoder checkpoint |
| `--config PATH`, `--set KEY=VALUE` | `configs/stwm.toml` | device, test set and dashboard folder come from the config |
| `--alpha A` | `transfer.alpha` (0.6) | style strength |
| `--bands SIGMA ...` | no split | multi-band transfer; run once with and once without to compare |
| `--chunk N`, `--cache-mb MB` | 2, 1024 | as in `stylize.py` |

## Benchmarking against published methods: `benchmark.py`

`evaluate.py` scores STWM against its own gates; `benchmark.py` scores it the way published video
style transfer papers do (MPI Sintel clips with rendered optical flow, warping error, LPIPS, Gram
loss, CFSD, ArtFID), next to AdaIN and three trivial anchors, so the numbers have something to be
compared with. `get_sintel.py` downloads the clips. Commands, scores, options and cost (several
hours on a CPU for the full run) are in the [benchmark guide](benchmark.md).

```bash
uv run ../utils/scripts/get_sintel.py          # 10 Sintel clips with flow and occlusion maps
uv run ../utils/scripts/get_paintings.py --count 10 --out ../datasets/sintel/styles --exclude ../datasets/davis/train/paintings ../datasets/davis/test/paintings
uv run scripts/benchmark.py --time-judges 8    # how long the full run would take on this machine
uv run scripts/benchmark.py                    # the full run -> outputs/bench (summary.md, pareto.png)
```

## Tests

```bash
uv run pytest                      # this version's 31 tests, about 60 s on a CPU, synthetic data only
cd ../utils && uv run pytest       # the 36 tests of the shared code (needs `uv sync --extra dev` there once)
```

## Reproducing the published run

The README's [last section](../README.md#how-it-was-trained-and-how-to-reproduce-it) describes the
run the figures come from. The same steps as commands:

```bash
uv sync --extra dev

# training data: 60 DAVIS clips (the 12 calm ones, then A to Z) and 600 paintings
uv run ../utils/scripts/get_davis.py --count 60
uv run ../utils/scripts/get_paintings.py --count 600

# test set, disjoint from the training data: 6 clips, 12 paintings
uv run ../utils/scripts/get_davis.py --count 6 --out ../datasets/davis/test/videos --exclude ../datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py --count 12 --out ../datasets/davis/test/paintings --exclude ../datasets/davis/train/paintings

uv run trainboard serve --logdir runs          # second terminal, http://localhost:6006
uv run scripts/train.py decoder                # configs/stwm.toml: 20,000 steps, seed 0

# the two test pairs shown in the README, at alpha 0.6
uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-paragliding.avi --style ../datasets/davis/test/paintings/aic-25749.jpg
uv run scripts/stylize.py --video ../datasets/davis/test/videos/davis-night-race.avi --style ../datasets/davis/test/paintings/aic-72398.jpg
uv run scripts/evaluate.py --max-videos 0 --max-styles 0   # every test clip with every test painting
```

The paintings are fetched from a live museum API, so a later download can return a different set
of 600; the clips are fixed. Training is not bit-for-bit deterministic on a CPU (thread scheduling),
so expect the curves to match in shape and the final numbers to within a few tenths of a dB.


## Speed and memory, in detail

### Training

Measured on a 4-core cloud CPU (no GPU) with the default configuration: 1.4 to 2.0 s per
training step of 32 frames at 128 px crops (the range is the load of the shared machine), so
the default 20,000 steps take about 8 to 11 hours. About half of each step is the backward
pass, mostly through the decoder's convolutions and through the frozen encoder for the
perceptual term. The gates are re-checked at every validation pass, so you can tell early
whether a run is on track; the dashboard shows the time left.

Memory: about 4.5 GB peak RAM for training at the defaults (measured peak resident memory,
8 clips of 4 frames per step). Most of it is activations kept for the backward pass, so
`--set decoder.batch_clips=4` brings it to about 2.6 GB (and each step to about half the time).

The published run (the README's last section) took 18 h 58 min on a desktop CPU and peaked at
4.4 GB of RAM.

### Inference

About 0.36 s per frame at 480p on the same CPU (default model, one band). The first
pass encodes the clip to fit the transport map. When its latents fit in `--cache-mb` (float16,
about 2.3 MB per 480p frame and band; 1024 MB by default, so about 440 frames at 480p) they are
kept, and the second pass only transports and decodes; a longer clip is encoded again instead, so
it never sits in memory as latents. Three other details keep it fast, none of which changes the
result beyond float rounding: the encoder's GRN layers are swapped for an equivalent that is about
2x faster on a CPU (`FastGRN` in `stwm_utils/nn.py`), the decoder runs channels-last, and frames are
encoded 2 at a time (`--chunk`: on 4 cores, 8 at a time costs about 1.1 GB more at the same speed).
Before these, the same clip took 0.72 s per frame.

Memory: about 1.5 GB peak RAM for a 24-frame 480p clip and 1.9 GB for 96 frames: it grows by
about 5 MB per 480p frame (the frames themselves and the cached latents). The Lab colour finish
fits and applies its map a few frames at a time (`mkl_colour_uint8` in `stwm_utils/colour.py`); when it
worked on the whole clip at once in float64 it cost about 43 MB per 480p frame, and the same
clips peaked at 3.2 and 6.0 GB.

With `--bands`, encoding time grows with the number of sigmas, and the latent cache holds one
map per band ([multi-band transfer](../README.md#an-experiment-multi-band-transfer)).

## Layout

```
configs/      stwm.toml (default), smoke.toml (2-minute synthetic check), jepa_scratch.toml (fallback)
scripts/      train.py, stylize.py, evaluate.py, benchmark.py, inspect_bands.py
.scripts/     factorrial-bands-alpha-evaluation.sh (+ example .json): stylize.py over a bands x alpha grid
docs/         usage.md (this guide), benchmark.md (the benchmark guide),
              images/ (the README's figures and dashboard screenshots)
tests/        end to end (train D briefly, then stylise), bands, the inference speed-ups (same results
              as the plain path), the bands x alpha grid script, inspect_bands.py, a full benchmark run
              on synthetic clips
stwm/
  pipeline.py   the STWM class: a checkpoint in, a stylised clip out, in two passes (the second
                reuses the first's latents when they fit in --cache-mb)
  bands.py      the multi-band split: blur sigmas and the Gaussian blur
```

Everything else this version runs on lives in the shared package [`../utils`](../../utils)
(`stwm_utils`), used by every STWM version:

```
../utils/stwm_utils/
  config.py     defaults as dataclasses, then the TOML file, then --set overrides
  data.py       caching videos and paintings, clip sampling, synthetic data, uint8 <-> float frames
  nn.py         shared blocks: per-position LayerNorm, blurred downsampling, the ConvNeXt block, FastGRN
  encoders.py   the frozen encoders, the from-scratch JEPA encoder, per-channel latent statistics
  decoder.py    D: its block is a ConvNeXt block that also reads the previous frame's features
  dynamics.py   P_dyn, the next-latent predictor
  sigreg.py     SIGReg and the effective rank, for the JEPA fallback
  transfer.py   Gaussian optimal transport in latent space (with the optional noise-gain cap)
  colour.py     the Lab colour finish (MKL)
  flow.py       DIS optical flow, warping, the visible-pixel mask
  metrics.py    the training and evaluate.py scores: PSNR, SSIM, sliced W2, flicker, edges, colour closed
  judges.py     the benchmark's scores: warping error on chained flow, LPIPS, Gram, CFSD, ArtFID
  baselines.py  what the benchmark compares STWM with: input, colour only, alpha 0, AdaIN
  training.py   the stages (decoder, dynamics, jepa) on shared helpers for setup, resume, optimiser,
                update step and checkpoints
  evaluation.py, bench.py, scripting.py   what evaluate.py, benchmark.py and stylize.py share
../utils/scripts/   get_davis.py, get_paintings.py, get_sintel.py, get_bsds.py (the dataset downloaders)
../datasets/        what they download, shared by every version: davis/ (this version's training and
                    test data), sintel/ (the benchmark), bsds/ (grouping); git-ignored but for its READMEs
```

Generated folders (git-ignored): `cache/` (frames as arrays), `checkpoints/`
(`checkpoints/decoder.pt` is always the best decoder so far), `runs/` (dashboard logs),
`outputs/` (stylised videos).
