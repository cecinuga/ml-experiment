# STWM: Style Transfer World Model

STWM is video style transfer with **no attention, no labels and no paired data**, built as an
attention-free "style transfer world model":

```
frames ──E (frozen)──► latents ──T_α (closed form)──► stylised latents ──D (trained)──► frames ──colour finish──► output
style  ──E (frozen)──► latent cloud ──┘ (fits T once per clip)
```

| Module | What it is | Parameters | Where the weights come from |
|---|---|---|---|
| **E**, encoder | ConvNeXt-V2 Tiny, stages 0-1 (192 channels at 1/8 resolution) | 1.24M | open weights (FCMAE, self-supervised), frozen |
| **T_α**, transfer | Gaussian optimal-transport map between latent clouds | 0 | computed per clip, in closed form |
| **D**, decoder | causal convolutional decoder | 1.27M | **trained here**: the only training STWM needs |
| P_dyn, world model | convolutional next-latent predictor | 2.3M | optional (`train.py dynamics`); not used by the closed-form transfer |

Everything trains and runs on a CPU. Training is watched live in a local dashboard
([`../training-dashboard`](../training-dashboard)), shared with other experiments.

**Where this version sits.** The research behind STWM laid out four ways to do the transfer
step, ordered by how much they learn: a closed-form transport map (this code); minimising a
content + style + time energy at inference; a small convolutional residual predictor with a
strength knob; a convolutional flow-matching model. The closed-form map goes first because it
needs the least data and training, and it answers the question the others depend on: does a
frozen, self-supervised latent space carry style at all?

**Contents:** [Quick start](#quick-start) · [Usage](#usage) (setup, data, training, stylising, bands × alpha grid,
evaluating, benchmarking, tests) · [How it works](#how-it-works) · [Cost](#cost) ·
[What is still open](#what-is-still-open) · [Layout](#layout) · [References](#references)

## Quick start

```bash
cd style-transfer-world-model.v0.1
uv sync --extra dev                          # PyTorch (CPU wheels), timm, OpenCV, the dashboard
cp .env.example .env                         # optional: a Hugging Face token (Setup, below)

# training data, then a test set that training never sees (--exclude skips what data/train already has)
uv run scripts/get_davis.py                  # 12 calm DAVIS clips -> data/train/videos
uv run scripts/get_paintings.py              # 600 public-domain paintings -> data/train/paintings
uv run scripts/get_davis.py --count 6 --out data/test/videos --exclude data/train/videos
uv run scripts/get_paintings.py --count 12 --out data/test/paintings --exclude data/train/paintings

uv run trainboard serve --logdir runs        # the dashboard, in a second terminal -> http://localhost:6006
uv run scripts/train.py decoder              # the only training STWM needs (8 to 11 h on a 4-core CPU)

uv run scripts/stylize.py --video data/test/videos/davis-paragliding.avi --style data/test/paintings/aic-25749.jpg
uv run scripts/evaluate.py                   # the gates, on the test set
uv run scripts/benchmark.py                  # against published methods, on MPI Sintel (Benchmarking, below)
```

Before downloading anything, `uv run scripts/train.py decoder --config configs/smoke.toml` runs the
whole path in two minutes on procedural data (random encoder weights: it proves the plumbing and
fills the dashboard, it learns nothing useful).

## Usage

Every script prints its options with `--help`. The tables below are the same options, with notes.

### Setup

```bash
uv sync --extra dev        # PyTorch (CPU wheels), timm, OpenCV, the dashboard, pytest
cp .env.example .env       # optional, see below
```

With an NVIDIA GPU, delete the two `pytorch-cpu` lines under `[tool.uv.sources]` in
`pyproject.toml` first (PyPI's default wheels include CUDA), then pass `--device cuda` to the scripts
(`--set run.device=cuda` for training and evaluation).

The frozen encoder's weights (about 110 MB) are downloaded from the Hugging Face hub the first
time they are needed, then read from the local cache with no network request (`stwm/hub.py`).
Two optional settings, read from `.env` (a variable already set in the shell wins over the file):

| Variable | What it does |
|---|---|
| `HF_TOKEN` | Hugging Face access token ([settings/tokens](https://huggingface.co/settings/tokens), "read" is enough). Used only when the weights are not cached yet; lifts the anonymous rate limit. |
| `HF_HUB_CACHE` | Where downloaded weights are kept (default `~/.cache/huggingface/hub`). |

**Dashboard.** Build the UI once (see [`../training-dashboard/README.md`](../training-dashboard/README.md)),
then run `uv run trainboard serve --logdir runs` **from this folder** and open http://localhost:6006.
`uv run` uses the nearest `pyproject.toml` up the tree, and this folder's is the one that installs
the dashboard with PyTorch.

### Data: `get_davis.py`, `get_paintings.py`

Data comes in three parts, and no clip or painting is in more than one of them:

```
data/train/videos, data/train/paintings   training (data.video_dirs, data.painting_dirs); train.py holds out
                                          the last 2 videos and 10% of the paintings as validation, which
                                          picks the best checkpoint
data/test/videos,  data/test/paintings    test set (data.test_video_dirs, data.test_painting_dirs): only
                                          evaluate.py reads it, so its scores are on unseen material
```

```bash
uv run scripts/get_davis.py                    # 12 calm DAVIS 2017 clips -> data/train/videos
uv run scripts/get_davis.py --count 40         # 40 clips: the 12 calm ones first, then A to Z (90 in total)
uv run scripts/get_paintings.py --count 600    # public-domain paintings -> data/train/paintings
uv run scripts/get_davis.py --count 6 --out data/test/videos --exclude data/train/videos            # test set
uv run scripts/get_paintings.py --count 12 --out data/test/paintings --exclude data/train/paintings
uv run scripts/get_davis.py --list             # the names of all clips
```

| `get_davis.py` | Default | What it does |
|---|---|---|
| `--sequences NAME ...` | the 12 calm clips | clips by name, as `--list` prints them |
| `--count N` | | how many clips `--out` should hold; clips already there count, so a larger N only adds the difference |
| `--exclude DIR ...` | | skip every clip already in these folders, e.g. `data/train/videos` when building the test set |
| `--list` | | print the names of all clips and exit |
| `--out DIR` | `data/train/videos` | where the clips go |
| `--quality Q` | 95 | JPEG quality of each stored frame |
| `--url URL` | the official 480p zip | where DAVIS comes from |
| `--cache DIR` | `data/davis` | where the whole zip goes if the server does not do range requests |

DAVIS ships one zip of several hundred MB. The script reads it in place with HTTP range requests
and fetches only the clips asked for, a few MB each; without range support it downloads the zip
once into `--cache`. Clips are stored as MJPG `.avi`, one JPEG per frame: an mp4 codec's artefacts
change from frame to frame, a flicker of their own that the evaluation would count. DAVIS is for
research use.

| `get_paintings.py` | Default | What it does |
|---|---|---|
| `--count N` | 600 | how many paintings `--out` should hold (existing ones count) |
| `--exclude DIR ...` | | skip every painting already in these folders, e.g. `data/train/paintings` when building the test set |
| `--out DIR` | `data/train/paintings` | where they go, with `SOURCES.csv` (title, artist, id of every image) |
| `--width PX` | 843 | image width; 843 is the size the museum caches, so it is the fastest |
| `--delay S` | 1.0 | seconds between requests; the API asks for at least 1 |

The design wants a few hundred to two thousand paintings: the decoder must learn to draw painted
textures, and validation needs held-out styles. The script takes only works the Art Institute of
Chicago's API marks public domain (CC0 images) and of type "Painting". Any folder of images works
just as well: drop your own into `data/train/paintings`.

### Training: `train.py`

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
| `--config PATH` | `configs/stwm.toml` | the config; every key and its default is in `stwm/config.py` |
| `--set KEY=VALUE` | | override one config value (repeatable), e.g. `--set decoder.lr=5e-4` |
| `--resume PATH` | | continue from a `last.pt` of the same stage, in the same dashboard run |
| `--decoder PATH` | `checkpoints/decoder.pt` | `dynamics` only: reuse this decoder's latent statistics |

Every stage writes `checkpoints/STAGE/RUN/last.pt` (and `best.pt` for the decoder), and
`checkpoints/decoder.pt` is always the best decoder so far: the default `--ckpt` of the other
scripts. Configs: `stwm.toml` (default), `smoke.toml` (two-minute check, random encoder weights:
it proves the plumbing and fills the dashboard, it learns nothing useful), `jepa_scratch.toml`
(the fallback).

### Stylising: `stylize.py`

```bash
uv run scripts/stylize.py --video data/test/videos/davis-paragliding.avi --style data/test/paintings/aic-25749.jpg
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
| `--bands SIGMA ...` | no split | multi-band transfer: each SIGMA is a blur in pixels and makes one band, with its own transport map ([how it works](#3-multi-band-transfer---bands-experimental)). Start with 0 to stylise the finest detail too; without 0, detail finer than the first SIGMA is kept from the input. `--bands 0` is the same as no split. |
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

### Bands × alpha grid: `.scripts/factorrial-bands-alpha-evaluation.sh`

Runs `stylize.py` once for every pair of a `--bands` setting and an `--alpha` listed in a JSON
file (a full factorial design), on one video and one painting, then puts every pair's scores in
one table. It is the quickest way to test the multi-band hypothesis by eye and by number: the `[0]`
row is the single-map baseline, the other rows are the splits to compare with it.

```bash
.scripts/factorrial-bands-alpha-evaluation.sh --out outputs/factorial .scripts/factorrial-bands-alpha-evaluation.json \
    data/test/videos/davis-paragliding.avi data/test/paintings/aic-25749.jpg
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

### Seeing the bands on one image: `inspect_bands.py`

Shows what `--bands` does on a single frame: what each band contains, what each band's map
changes, and several settings side by side, each against the single-map transfer. It decodes one
frame, so a first look takes seconds instead of a full `stylize.py` run.

```bash
uv run scripts/inspect_bands.py --video data/test/videos/davis-paragliding.avi --style data/test/paintings/aic-25749.jpg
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

### Evaluating: `evaluate.py`

```bash
uv run scripts/evaluate.py                                   # test set: first 3 videos x first 3 paintings
uv run scripts/evaluate.py --max-videos 0 --max-styles 0     # every test video with every test painting
uv run scripts/evaluate.py --videos data/test/videos/davis-parkour.avi --styles data/test/paintings
uv run scripts/evaluate.py --bands 0 2 8                     # the same gates with the multi-band transfer
```

Every (video, style) pair is stylised and scored against the [gates](#5-gates-how-you-know-it-works):
flicker, edges kept and, with two or more styles, the reference swap. The results go to the
dashboard as a run tagged `evaluate`: one step per pair, the gates, and an image grid per video.
If the test set is empty, it falls back to the validation split of the training data, and says so.

| Option | Default | What it does |
|---|---|---|
| `--videos PATH ...` | the test set, `data/test/videos` | video files or folders |
| `--styles PATH ...` | the test set, `data/test/paintings` | style images or folders |
| `--max-videos N`, `--max-styles N` | 3, 3 | use the first N; 0 = all |
| `--frames N` | 48 | frames per video |
| `--size PX` | 256 | short side of the evaluated frames |
| `--ckpt PATH` | `checkpoints/decoder.pt` | decoder checkpoint |
| `--config PATH`, `--set KEY=VALUE` | `configs/stwm.toml` | device, test set and dashboard folder come from the config |
| `--alpha A` | `transfer.alpha` (0.6) | style strength |
| `--bands SIGMA ...` | no split | multi-band transfer; run once with and once without to compare |
| `--chunk N`, `--cache-mb MB` | 2, 1024 | as in `stylize.py` |

### Benchmarking: `get_sintel.py`, `benchmark.py`

`evaluate.py` checks STWM against its own gates. `benchmark.py` places it among published methods, on
the protocol of the feed-forward video style transfer papers (ReReVST, CCPL, CAP-VSTNet): MPI Sintel
clips, whose optical flow is rendered rather than estimated, a fixed set of style images, and the
scores those papers report. Every method runs on the same (clip, style) pairs at the same size, so
every comparison is paired. Numbers printed in papers are not comparable with these (each paper uses
its own flow network, resolution, frames and scaling): run the other methods here instead.

```bash
uv run scripts/get_sintel.py                   # 10 Sintel clips with flow and occlusion maps -> data/bench/sintel
uv run scripts/get_paintings.py --count 10 --out data/bench/styles --exclude data/train/paintings data/test/paintings
uv run scripts/benchmark.py --time-judges 8    # seconds per frame of every method and judge, and the full run's hours
uv run scripts/benchmark.py                    # STWM at 5 alphas, the 3 anchors, AdaIN -> outputs/bench
uv run scripts/benchmark.py --resume           # continue an interrupted run
uv run scripts/benchmark.py --export-inputs outputs/bench-inputs              # inputs for another method's code
uv run scripts/benchmark.py --methods input --external ccpl=outputs/ccpl --out outputs/bench-ccpl
```

What each pair is scored on (↓ lower is better, ↑ higher):

| Score | What it measures | Judge network |
|---|---|---|
| `warp_1` ↓ | warping error of Lai et al. (2018): squared RGB distance (pixels in [0, 1], summed over channels) between frame t and frame t + 1 warped back with the ground-truth flow, over pixels that stay visible | none |
| `warp_long` ↓ | the same between t and t + 10 (`--long-gap`), the flow chained frame by frame: slow drift that `warp_1` misses | none |
| `drift` ↓ | `warp_long` / `warp_1`: how much the error grows with time; one transport map per clip should keep STWM's low | none |
| `flicker` ↓ | `evaluate.py`'s contrast-normalised flicker, relative to the input (1 = as steady), here on ground-truth flow | none |
| `lpips` ↓ | LPIPS v0.1 between content frame and output: perceptual content distance | AlexNet |
| `cfsd` ↓ | CFSD: does each patch still resemble the same other patches? Structure, whatever the colours | VGG19 to relu3_1 |
| `ssim` ↑, `edges` ↑ | structural similarity and Sobel edge correlation with the content | none |
| `gram` ↓ | Gram loss to the style image, mean over relu1_1 to relu5_1 | VGG19 |
| `colour_closed` ↑ | share of the Lab colour distance to the style closed, as in `evaluate.py` | none |
| `fid_art` ↓, `artfid` ↓ | per method, not per pair: FID between all its outputs and the style images in ArtFID's art-trained Inception, and ArtFID = (1 + LPIPS)(1 + FID) | Inception-v3 |

The heavy judges (CFSD, Gram, Inception) run on every 10th frame (`--every`). The VGG is the
normalised VGG19 of the AdaIN lineage, the same one CCPL and CAP-VSTNet compute Gram loss with; it
is never STWM's own encoder, which the transport matches by construction. Two caveats: Gram loss
favours AdaIN, which matches VGG statistics by construction; and FID against 10 style images
(a rank-9 covariance) ranks methods within one run but is not comparable across runs with other styles.
CFSD's papers give no softmax temperature; here it is the channel count (raw products make every
row one-hot), so compare CFSD within this benchmark only.

| Method | What it is |
|---|---|
| `input` | the source unchanged: the content ceiling and the floor of the time scores |
| `colour` | MKL colour transfer alone, STWM's own colour finish: how much of a style score is only colour |
| `stwm-a0` | STWM at alpha 0, no colour finish: encoder then decoder, the decoder's own losses |
| `stwm@A` | STWM at each `--alphas` value, colour finish as in `stylize.py` |
| `adain` | AdaIN (Huang and Belongie, 2017), per frame, with the authors' released weights: STWM's transport restricted to diagonal covariances |
| `NAME` (`--external NAME=DIR`) | any other method, run with its own code on `--export-inputs`'s frames: one folder `DIR/<clip>__<style>/` of frames (or a video) per pair |

Outputs in `--out`: `results.csv` (one row per method and pair, written as it goes), `summary.csv`
and `summary.md` (mean and 95% bootstrap interval over pairs for every score, `fid_art` and
`artfid`, and each method minus `--reference` pair by pair), `pareto.png` (content distance against
style distance and against flicker; lower-left is better, STWM's alphas joined into a curve),
`features/` (the Inception features), `settings.json`; and a dashboard run tagged `benchmark`.

Judge and AdaIN weights download on first use and are checked by SHA-256: AdaIN's normalised VGG19
(80 MB) and decoder (14 MB) from its GitHub release, the LPIPS calibration layers (6 KB) with
torchvision's AlexNet, and ArtFID's Inception from the Hugging Face hub. Measured on a 4-core
cloud CPU at 512 × 216: AdaIN 0.3 to 0.4 s per frame, Gram 0.24 s, CFSD 0.5 s; `--time-judges`
gives the numbers for your machine and the hours a full run will take.

| `get_sintel.py` | Default | What it does |
|---|---|---|
| `--sequences NAME ...` | the 10 benchmark clips | sequences by name, as `--list` prints them, or `all` (23 sequences, 1,064 frames) |
| `--frames N` | 0 = all | first N frames of each sequence |
| `--pass {final,clean}` | `final` | `final` has motion blur, fog and lighting effects; `clean` has none |
| `--list` | | print the names of all sequences and exit |
| `--out DIR` | `data/bench/sintel` | one folder per clip: `frames/` (PNG, copied without re-encoding), `flow.npz` (forward flow, occlusion and invalid-pixel maps) |
| `--mirror {eu,us}` | `eu` | download server |
| `--cache DIR` | `data/sintel` | where the zips go if the server does not do range requests (1.7 GB of images, 3.1 GB of flow) |

The zips are read in place with range requests, as in `get_davis.py`; the flow fields are most of
the bytes, so the 10 clips cost roughly 2 GB of download and under 1 GB on disk.

| `benchmark.py` | Default | What it does |
|---|---|---|
| `--sintel DIR`, `--clips NAME ...` | `data/bench/sintel`, all | the clips; a clip folder without `flow.npz` falls back to DIS flow |
| `--frames N` | 50 | first N frames of each clip |
| `--scale S` | 0.5 | resize factor: 1024 × 436 becomes 512 × 216 after cropping to multiples of 8 |
| `--styles PATH ...`, `--max-styles N` | `data/bench/styles`, 10 | style images; the run stops if one is also a training painting (same bytes) |
| `--style-size PX` | `transfer.style_size` (256) | short side of each style image, as every method gets it |
| `--methods NAME ...` | all five | `input`, `colour`, `stwm-a0`, `stwm`, `adain` |
| `--alphas A ...` | 0.2 0.4 0.6 0.8 1.0 | STWM's strengths, one method each |
| `--bands SIGMA ...` | no split | STWM's multi-band transfer |
| `--adain-alpha A` | 1.0 | AdaIN's strength |
| `--external NAME=DIR` | | score another method's outputs (repeatable) |
| `--ckpt`, `--config`, `--set` | as in `evaluate.py` | STWM's checkpoint and config |
| `--every N` | 10 | heavy judges on every Nth frame |
| `--long-gap K` | 10 | frame gap of `warp_long` |
| `--skip JUDGE ...` | | leave out `cfsd`, `gram` or `artfid` |
| `--reference METHOD` | `stwm@<transfer.alpha>` | the method the others are compared with, pair by pair |
| `--bootstrap N` | 1000 | bootstrap resamples for the intervals |
| `--judge-weights {pretrained,random}` | `pretrained` | `random`: no downloads, meaningless numbers; for tests |
| `--out DIR` | `outputs/bench` | results folder |
| `--resume` | | skip the pairs `results.csv` already has (refused if the data or judges changed) |
| `--save-videos` | | also write every stylised clip as MJPG `.avi` |
| `--export-inputs DIR` | | write the frames and styles exactly as the methods get them, then exit |
| `--time-judges N` | | time every method and judge on N frames, estimate the full run, then exit |

### Tests

```bash
uv run pytest      # 65 tests, about 70 s on a CPU, synthetic data only
```

## How it works

### 1. Why most of it is not trained

A JEPA-style latent space has to come from somewhere, and training one from scratch is the
expensive part (we estimated about 34 CPU-hours for the encoder alone). So the
encoder is reused frozen, from open weights, and only what has no open-weight equivalent is
trained: the decoder for that encoder's latent space.

Which open encoder? Three constraints decide it:

1. **No attention**: a convolutional network.
2. **Self-supervised**: no labels anywhere in the pipeline.
3. **Not colour-invariant.** A self-supervised encoder becomes invariant to whatever its
   training augments. Most contrastive and joint-embedding models (SimCLR, DINO, VICReg, and
   LeJEPA's recipe) use strong colour jitter and grayscale, so they learn to ignore exactly
   the palette that style transfer needs.

ConvNeXt-V2 pretrained with **FCMAE** (a fully convolutional masked autoencoder) meets all
three: convolutional, self-supervised, and MAE-style pretraining only crops and flips.
Cut after stage 1 it is a 1.24M-parameter network with a ~220 px receptive field at stride 8,
the same regime as VGG's `relu4_1`, the layer most arbitrary-style-transfer methods use.

Alternatives, behind one config switch (`encoder.kind`):

* `vicreg_resnet50`: ResNet-50 trained with VICReg, the joint-embedding method of LeCun's
  JEPA position paper, cut after `layer2` (1.4M, 512 channels at 1/8). Closer to "JEPA" in
  spirit, but colour-jittered in pretraining: kept as a comparison.
* `jepa`: the design's own encoder (blur-pooled ConvNeXt, 3.4M) trained from scratch as
  a JEPA world model, `train.py jepa`. This is the fallback if the frozen encoder fails the
  decoder's gates (held-out paintings reconstruct much worse than video, which would mean the
  encoder drops painted appearance).

Weights licence: the FCMAE checkpoints are CC-BY-NC 4.0 (research use).

### 2. The transfer: optimal transport in closed form

Treat every latent vector of the clip (every position of every frame) as a sample, and model
the clip as a Gaussian $\mathcal N(\mu_c, \Sigma_c)$; same for the style image,
$\mathcal N(\mu_s, \Sigma_s)$. The map that turns the first distribution into the second while
moving the vectors as little as possible (the Monge map) is affine:

$$T(z) = \mu_s + A\,(z - \mu_c), \qquad A = \Sigma_c^{-1/2}\left(\Sigma_c^{1/2}\,\Sigma_s\,\Sigma_c^{1/2}\right)^{1/2}\Sigma_c^{-1/2}$$

**The knob** slides along the straight transport path (McCann interpolation):
$T_\alpha(z) = (1-\alpha)\,z + \alpha\,T(z)$. This is not an arbitrary blend. Measure content
as "how far the latents moved" and style as the squared Wasserstein distance to the style
distribution; along the path they are $\alpha^2 W^2$ and $(1-\alpha)^2 W^2$, and minimising
$L_v + \lambda L_s$ over *every possible* map lands exactly on this path at

$$\alpha = \frac{\lambda}{1+\lambda}.$$

So the two-term objective (content + style, a trade-off weight) is solved exactly, with no
training, in a world where style is Gaussian statistics. `stylize.py` takes the knob in three
equivalent forms: `--alpha`, `--lam` (the weight λ), or `--rho`, the share of squared style
distance to close, since the remaining distance is $(1-\alpha)W$ and so
$\alpha = 1 - \sqrt{1-\rho}$.

**Why it is temporally coherent for free.** $T_\alpha$ is one affine map applied identically at
every position of every frame. A bilinear warp mixes positions with weights that sum to one;
an affine map mixes channels. They commute: $T(\mathrm{warp}(z)) = \mathrm{warp}(T(z))$ (there is
a test for this). So if the content latents move coherently with the video, the stylised
latents move coherently too. No optical flow, no temporal loss.

**Why clip-level statistics.** One frame at 256 px gives 1,024 latent vectors for a
192-dimensional covariance: noisy eigenvectors, so a per-frame map would wobble and the
colours would pump. Pooling the clip gives tens of thousands of samples and one map for all
frames. Covariances are regularised with $\varepsilon I$.

**Colour finish.** The same Gaussian transport in 3D, on Lab pixel colours (the
Monge-Kantorovich linear map), fitted once per clip and blended by the same knob unless
`--colour` says otherwise. One global map per clip, so it cannot add flicker either.

### 3. Multi-band transfer (`--bands`, experimental)

**Why.** One Gaussian per clip describes how features co-vary *at a position*; it says nothing
about the *scale* at which they vary, so a style's broad patches and its fine strokes end up pooled
in one covariance. Matching statistics band by band is the classic pyramid idea of texture
synthesis (Heeger and Bergen, 1995).

**How.** `--bands σ₁ … σ_K` (blur sigmas in pixels, any order) splits the latent by scale before
the transfer:

1. Blur the frames at each σ and encode each version: $L_k = \mathrm{norm}(E(G_{\sigma_k} * x))$.
2. Band $k$ is $B_k = L_k - L_{k+1}$, the detail the encoder loses between those two blurs; the
   last band is $L_K$ itself, the coarse base.
3. Split the style image with the same sigmas, so a band means the same size in latent cells on
   both sides.
4. Fit one map $T_k$ per band, from the clip's band to the style's band, move every band at the
   same α, and sum them before the decoder:

$$z' = r + \sum_k T_{k,\alpha}(B_k), \qquad r = \mathrm{norm}(E(x)) - L_1$$

$r$ is the detail finer than $\sigma_1$, kept from the input; it is zero when the list starts at
0, which stylises the finest detail too.

**What carries over.**

* The bands add up to the plain latent (the sum telescopes, even through the nonlinear encoder),
  so α = 0 is still the input, and `--bands 0` is exactly the single-map transfer.
* Each $T_k$ is still one affine map for the whole clip, and blurring commutes with motion, so the
  coherence argument holds band by band.

**What is new.** K covariances are matched instead of one: how strongly, and in which channel
combinations, features vary at each scale.

**Costs and limits.**

* Every σ is one more encoder pass per frame (one more if the list does not start at 0), so
  `--bands 0 2 8` encodes each frame about 3 times, in both passes unless the latents fit in
  `--cache-mb` (each band is one more latent map to keep).
* Correlations *between* bands are not matched: the known limit of per-band matching, which
  Portilla and Simoncelli addressed with cross-scale statistics.
* The summed latent is a mix the decoder never saw in training, so it may drift off what it
  decodes well.
* `--eps` is absolute, and fine bands carry less variance, so it holds them back more (the
  cautious direction).
* Not tested on real data yet: `evaluate.py --bands 0 2 8` runs the same gates, to compare with a
  run without it, and [`inspect_bands.py`](#seeing-the-bands-on-one-image-inspect_bandspy) shows each band and its effect on one frame.

### 4. The decoder: the one thing that is trained

D maps standardised latents (1/8 resolution) back to RGB. It is trained by reconstruction,
which needs no labels: encode a clip with the frozen E, decode, compare with the clip.

* **Causal, not autoregressive.** Each block concatenates its own depthwise-filtered features
  from the *previous frame's latent* (`[h_t, h_{t-1}]`), never the previous *output*. That is a
  temporal convolution over inputs: it lets D keep texture steady across frames, and an error
  in frame t cannot feed back into frame t+1. The first frame uses itself as "previous", so a
  still image is exactly a video that does not move.
* **Noisy latents in training.** $z + \sigma\epsilon$, $\sigma \sim U(0, 0.3)$ in standardised
  units: transport moves latents off the data, and D must still render them cleanly.
* **Loss.** $L_1 + 0.2\,(1-\mathrm{SSIM}) + 0.1\,\lVert E(\hat x) - E(x)\rVert^2$. The last term
  is a perceptual loss measured with the frozen encoder itself, so there is no VGG and no
  supervised network anywhere.
* **Data.** Video clips (4 frames, shared random crop, flips, time reversal) and paintings
  moved by a synthetic camera (affine pan / zoom / rotation plus a slow elastic warp), 30% of
  the time, so D learns to draw painted textures and keep them steady. No colour or blur
  augmentation.
* **Equivariance details.** Per-position LayerNorm (no BatchNorm or GroupNorm, which would make
  a pixel depend on the rest of the frame), reflect padding, bilinear upsampling (no
  transposed convolutions, no checkerboard).

### 5. Gates: how you know it works

| Stage | Gate | Why |
|---|---|---|
| decoder | PSNR(held-out video) − PSNR(held-out paintings) < 3 dB | E keeps painted appearance, so style statistics measured in it mean something |
| decoder | PSNR lost with latent noise σ = 0.2 < 2 dB | D renders transported (moved) latents cleanly |
| evaluate | flicker ≤ 1.3 for every (video, style) pair | contrast-normalised warp error, calibrated in the `world-diffusion-model` experiment; 1.0 = as steady as the input |
| evaluate | edges kept ≥ 0.5 | content survives |
| evaluate | reference swap: each output closest to its own style | the style really comes from the reference |
| dynamics (optional) | gain over "copy last latent" > 1.05 | the latent is predictable: world-model material |
| jepa (fallback) | effective rank / channels > 0.25, gain over copy > 1.05 | no collapse, real dynamics |

The dashboard shows each gate with its value and threshold, next to the curves that feed it,
and an "STWM preview" image every few hundred steps: a held-out clip stylised with a
held-out painting by the decoder as it is at that moment.

## Cost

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

### Inference

About 0.36 s per frame at 480p on the same CPU (default model, one band). The first
pass encodes the clip to fit the transport map. When its latents fit in `--cache-mb` (float16,
about 2.3 MB per 480p frame and band; 1024 MB by default, so about 440 frames at 480p) they are
kept, and the second pass only transports and decodes; a longer clip is encoded again instead, so
it never sits in memory as latents. Three other details keep it fast, none of which changes the
result beyond float rounding: the encoder's GRN layers are swapped for an equivalent that is about
2x faster on a CPU (`FastGRN` in `stwm/nn.py`), the decoder runs channels-last, and frames are
encoded 2 at a time (`--chunk`: on 4 cores, 8 at a time costs about 1.1 GB more at the same speed).
Before these, the same clip took 0.72 s per frame.

Memory: about 1.5 GB peak RAM for a 24-frame 480p clip and 1.9 GB for 96 frames: it grows by
about 5 MB per 480p frame (the frames themselves and the cached latents). The Lab colour finish
fits and applies its map a few frames at a time (`mkl_colour_uint8` in `stwm/transfer.py`); when it
worked on the whole clip at once in float64 it cost about 43 MB per 480p frame, and the same
clips peaked at 3.2 and 6.0 GB.

With `--bands`, encoding time grows with the number of sigmas, and the latent cache holds one
map per band ([multi-band transfer](#3-multi-band-transfer---bands-experimental)).

## What is still open

* STWM has not been trained on real data yet: everything here has been run end to end
  on synthetic data only (tests and smoke runs). The first real decoder run is the next step.
* Style here is second-order statistics of 8-px cells. Brush strokes larger than a latent cell
  are out of reach by construction; the learned transfer variants (energy minimisation at
  inference, then a small learned predictor) address that. `--bands` adds statistics per
  scale, which may help part of the way; untested.
* The ConvNeXt downsampling layers are stride-2 patchify convolutions without a blur filter,
  so sub-pixel motion can alias a little. The flicker gate will tell whether it matters.

## Layout

```
configs/      stwm.toml (default), smoke.toml (2-minute synthetic check), jepa_scratch.toml (fallback)
scripts/      train.py, stylize.py, evaluate.py, benchmark.py, inspect_bands.py, get_davis.py, get_paintings.py,
              get_sintel.py
.scripts/     factorrial-bands-alpha-evaluation.sh (+ example .json): stylize.py over a bands x alpha grid
tests/        transfer maths (incl. warp commutation), causality, SIGReg, data, end to end, bands,
              the inference speed-ups (same results as the plain path), the bands x alpha grid script,
              inspect_bands.py (its 'all bands' picture is stylize.py's output), the benchmark (judges with
              known answers, get_sintel.py on fake zips, benchmark.py end to end with random judge weights)
stwm/
  config.py     defaults as dataclasses, then the TOML file, then --set overrides
  data.py       caching videos and paintings, clip sampling, synthetic data, uint8 <-> float frames
  nn.py         shared blocks: per-position LayerNorm, blurred downsampling, the ConvNeXt block, FastGRN
  encoders.py   the frozen encoders, the from-scratch JEPA encoder, per-channel latent statistics
  decoder.py    D: its block is a ConvNeXt block that also reads the previous frame's features
  dynamics.py   P_dyn, the next-latent predictor
  sigreg.py     SIGReg and the effective rank, for the JEPA fallback
  transfer.py   Gaussian optimal transport in latent space and the Lab colour finish
  pipeline.py   the STWM class: a checkpoint in, a stylised clip out, in two passes (the second
                reuses the first's latents when they fit in --cache-mb)
  metrics.py    every score in one place: PSNR, SSIM, sliced W2, flicker, edges, colour closed
  judges.py     the benchmark's scores: warping error (chained flow), LPIPS, CFSD, Gram, art-Inception FID,
                bootstrap intervals
  baselines.py  the benchmark's in-process methods: the anchors and AdaIN
  train.py      the three stages (decoder, dynamics, jepa) on shared helpers for setup, resume,
                optimiser, update step and checkpoints
```

Generated folders (git-ignored): `data/`, `cache/` (frames as arrays), `checkpoints/`
(`checkpoints/decoder.pt` is always the best decoder so far), `runs/` (dashboard logs),
`outputs/` (stylised videos, benchmark results).

## References

* Balestriero and LeCun, *LeJEPA* (2025), and Maes et al., *LeWorldModel* (2026): SIGReg and the two-term JEPA world model used by the fallback stage.
* Woo et al., *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders* (2023): the FCMAE encoder.
* Bardes, Ponce and LeCun, *VICReg* (2022): the alternative encoder.
* Mroueh, *Wasserstein Style Transfer* (2020), and Li et al., *Learning Linear Transformations for Fast Image and Video Style Transfer* (2019): Gaussian transport as style transfer, and why linear maps suit video.
* Pitié and Kokaram (2007): the MKL colour transfer.
* Heeger and Bergen, *Pyramid-Based Texture Analysis/Synthesis* (1995), and Portilla and Simoncelli, *A Parametric Texture Model Based on Joint Statistics of Complex Wavelet Coefficients* (2000): matching statistics band by band, and what that misses.
* Zhang, *Making Convolutional Networks Shift-Invariant Again* (2019): blurred downsampling.
* Pont-Tuset et al., *The 2017 DAVIS Challenge* (videos); the Art Institute of Chicago open-access API (paintings).
* Butler et al., *A Naturalistic Open Source Movie for Optical Flow Evaluation* (ECCV 2012): MPI Sintel, the benchmark clips.
* Lai et al., *Learning Blind Video Temporal Consistency* (ECCV 2018): the warping error. Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (CVPR 2018): LPIPS.
* Wright and Ommer, *ArtFID: Quantitative Evaluation of Neural Style Transfer* (2022); Chung et al., *Style Injection in Diffusion* (CVPR 2024): CFSD.
* Huang and Belongie, *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization* (ICCV 2017): AdaIN. Wu et al., *CCPL* (ECCV 2022), and Wen et al., *CAP-VSTNet* (CVPR 2023): the Sintel protocol.
* Ioannou and Maddock, *Evaluation in Neural Style Transfer: A Review* (Computer Graphics Forum, 2024): why no single video benchmark exists.
