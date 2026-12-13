# Benchmarking STWM: `get_sintel.py`, `benchmark.py`

`evaluate.py` checks STWM against its own gates (flicker, edges, reference swap). `benchmark.py` places it among published methods, on
the protocol of the feed-forward video style transfer papers (ReReVST, CCPL, CAP-VSTNet): MPI Sintel
clips, whose optical flow is rendered rather than estimated, a fixed set of style images, and the
scores those papers report. Every method runs on the same (clip, style) pairs at the same size, so
every comparison is paired. Numbers printed in papers are not comparable with these (each paper uses
its own flow network, resolution, frames and scaling): run the other methods here instead.

Part of the [usage guide](usage.md). Run from the `style-transfer-world-model.v0.1` folder:

```bash
uv run ../utils/scripts/get_sintel.py          # 10 Sintel clips with flow and occlusion maps -> ../datasets/sintel/clips
uv run ../utils/scripts/get_paintings.py --count 10 --out ../datasets/sintel/styles --exclude ../datasets/davis/train/paintings ../datasets/davis/test/paintings
uv run scripts/benchmark.py --time-judges 8    # seconds per frame of every method and judge, and the full run's hours
uv run scripts/benchmark.py                    # STWM at 5 alphas, the 3 anchors, AdaIN -> outputs/bench
uv run scripts/benchmark.py --resume           # continue an interrupted run
uv run scripts/benchmark.py --export-inputs outputs/bench-inputs              # inputs for another method's code
uv run scripts/benchmark.py --methods input --external ccpl=outputs/ccpl --out outputs/bench-ccpl
```

## Scores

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

## Methods

| Method | What it is |
|---|---|
| `input` | the source unchanged: the content ceiling and the floor of the time scores |
| `colour` | MKL colour transfer alone, STWM's own colour finish: how much of a style score is only colour |
| `stwm-a0` | STWM at alpha 0, no colour finish: encoder then decoder, the decoder's own losses |
| `stwm@A` | STWM at each `--alphas` value, colour finish as in `stylize.py` |
| `adain` | AdaIN (Huang and Belongie, 2017), per frame, with the authors' released weights: STWM's transport restricted to diagonal covariances |
| `NAME` (`--external NAME=DIR`) | any other method, run with its own code on `--export-inputs`'s frames: one folder `DIR/<clip>__<style>/` of frames (or a video) per pair |

## Outputs and cost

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

## Options

| `get_sintel.py` | Default | What it does |
|---|---|---|
| `--sequences NAME ...` | the 10 benchmark clips | sequences by name, as `--list` prints them, or `all` (23 sequences, 1,064 frames) |
| `--frames N` | 0 = all | first N frames of each sequence |
| `--pass {final,clean}` | `final` | `final` has motion blur, fog and lighting effects; `clean` has none |
| `--list` | | print the names of all sequences and exit |
| `--out DIR` | `../datasets/sintel/clips` | one folder per clip: `frames/` (PNG, copied without re-encoding), `flow.npz` (forward flow, occlusion and invalid-pixel maps) |
| `--mirror {eu,us}` | `eu` | download server |
| `--cache DIR` | `../datasets/sintel/zip` | where the zips go if the server does not do range requests (1.7 GB of images, 3.1 GB of flow) |

The zips are read in place with range requests, as in `get_davis.py`; the flow fields are most of
the bytes, so the 10 clips cost roughly 2 GB of download and under 1 GB on disk.

| `benchmark.py` | Default | What it does |
|---|---|---|
| `--sintel DIR`, `--clips NAME ...` | `../datasets/sintel/clips`, all | the clips; a clip folder without `flow.npz` falls back to DIS flow |
| `--frames N` | 50 | first N frames of each clip |
| `--scale S` | 0.5 | resize factor: 1024 × 436 becomes 512 × 216 after cropping to multiples of 8 |
| `--styles PATH ...`, `--max-styles N` | `../datasets/sintel/styles`, 10 | style images; the run stops if one is also a training painting (same bytes) |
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

## References

* Butler et al., *A Naturalistic Open Source Movie for Optical Flow Evaluation* (ECCV 2012): MPI Sintel.
* Lai et al., *Learning Blind Video Temporal Consistency* (ECCV 2018): the warping error.
* Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (CVPR 2018): LPIPS.
* Wright and Ommer, *ArtFID: Quantitative Evaluation of Neural Style Transfer* (2022).
* Chung et al., *Style Injection in Diffusion* (CVPR 2024): CFSD.
* Huang and Belongie, *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization* (ICCV 2017): AdaIN.
* Wu et al., *CCPL* (ECCV 2022), and Wen et al., *CAP-VSTNet* (CVPR 2023): the Sintel protocol this follows.
* Ioannou and Maddock, *Evaluation in Neural Style Transfer: A Review* (Computer Graphics Forum, 2024): why no single video benchmark exists.
