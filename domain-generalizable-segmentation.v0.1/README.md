# SF-InstUNet v0.1: a U-Net that keeps working when the images change

**A U-Net trained on one kind of image is excellent there and falls apart elsewhere, because it learns
the look of its training images along with the shapes. SF-InstUNet is a U-Net for instance
segmentation built to learn the shapes only: "style firewalls" on its skip connections, geometry heads
that never see the most style-laden one, and training views in which colour says nothing about the
class. No attention, no transformers, no diffusion: 0.52 M parameters, 2 MB of weights.**

This version is the network and its training run on **drawn scenes**, a small benchmark whose shortcut
is known by design, so that a failure can be explained. **It has not been trained on real photos.** What
it shows so far: the style augmentation does most of the work, and the architecture adds a smaller gain
on top, mostly on blurred and noisy images.

The commands live in the [usage guide](docs/usage.md).

**Contents:** [The problem](#the-problem) · [How it works](#how-it-works) ·
[How it learns](#how-it-learns) · [The benchmark](#the-benchmark) · [Results](#results) ·
[The model in numbers](#the-model-in-numbers) · [What a run records](#what-a-run-records) ·
[What is not done yet](#what-is-not-done-yet) · [References](#references) ·
[How it was tested](#how-it-was-tested)

## The problem

Say that in the training images every ellipse is red and every rectangle is blue. Two rules explain the
labels equally well, "ellipses are red" and "ellipses are round", and gradient descent takes the one
that is easier to compute: colour, one pixel at a time. Nothing in the training loss tells the two
apart, so the network looks perfect until the colours change.

A U-Net is especially exposed. Its skip connections carry the first layers' features, which are little
more than colour and local contrast, straight to the last layers. That is what makes its outlines sharp,
and it is also a short road for the shortcut.

There are three places to act, and SF-InstUNet acts on all three: what the skips may carry, which heads
may see them, and what the training images show.

## How it works

An encoder and decoder with four levels (16, 32, 64 and 128 channels), one residual block each.

**Style as statistics.** Much of an image's style is in each feature channel's mean and spread over the
image: a colour cast moves the means, contrast scales the spreads. Instance normalisation,
IN(x) = (x - mean) / spread, removes exactly those two numbers. It also removes some signal, so it is
used where style lives, in the shallow levels, and only on half of the channels (IBN-Net's layer).

**The skip firewall** (this project's own block) sits on every skip connection:

1. out = a · IN(x) + (1 - a) · x, with one learned number a per channel, the same for every image. At
   a = 1 a channel's gain and offset cannot pass; at a = 0 everything does. It starts at 0.9, 0.7 and
   0.5 from the shallowest skip to the deepest. Since a does not depend on the input, this is a weight
   like BatchNorm's scale, not attention.
2. DSU: in training, each channel's mean and spread are shaken by as much as they vary between the
   images of the batch, which makes up new, plausible styles.
3. In training, an image's whole skip is dropped one time in five, so the decoder has to be able to
   segment from the deep features alone.

**Objects from votes.** Four heads describe the objects pixel by pixel:

| Head | What it says | Sees the full-resolution skip? |
|---|---|---|
| class | background, or one of the classes | yes |
| signed distance | distance to the pixel's own object outline, negative inside | yes |
| centre | how close the pixel is to an object's centre (a heatmap) | **no** |
| offset | the vector from the pixel to its own object's centre | **no** |

The peaks of the centre map are the objects. Each object pixel adds its offset to its position, which
is its vote for a centre, and joins the nearest peak. Two touching objects of the same class are
separated this way, which a class map alone cannot do. Centres and offsets depend on geometry only and
vary slowly, so they lose nothing by being read one level before the end, ahead of the most style-laden
skip.

The mask of an object comes from the class head, whose outline is sharper, unless that head calls most
of the object background; then it comes from the distance map, which knows no classes. An object that
the class head misses is therefore still found, and reported as unknown.

## How it learns

Each step draws 16 scenes and shows two views of each. The labels are those of the drawing.

**Views.** One view in four gives every class region its own random style, one in four gives every
object its own, and the rest restyle the whole image. The difference matters. A whole-image style, even
a wild one, maps red to one colour and blue to another, so "one colour per class" still holds in every
view. Restyling the regions separately breaks the rule itself: colour stops being informative, and
shape is all that is left. The styles are random convolutions (GIN), Fourier amplitude mixing, and
gamma, contrast, noise, blur and inversion.

**Losses.** Both views learn from the labels: cross-entropy and Dice (class), L1 with a penalty on the
wrong side of the outline (distance), squared error weighted towards the peaks (centre), L1 over object
pixels (offset). SF-InstUNet also learns to answer the same for the two views, one of which is mirrored
half of the time:

| Agreement term | Weight | What it asks |
|---|---:|---|
| js | 1 | the two class maps are the same (Jensen-Shannon divergence) |
| centre | 10 | the two centre heatmaps are the same |
| offset | 0.1 | the two offset fields are the same |
| feature | 0.1 | the deepest features point the same way (cosine) |
| whitening | 0.1 | the channel covariances that change most between the views go to 0 (RobustNet) |

These weights grow from 0 over the first fifth of the run: early answers are noise, and agreeing on
noise teaches nothing.

**This training uses labels**, unlike the STWM versions in this repository. Here they cost nothing,
because the scenes are drawn from them; on real photos they would have to come from labelled datasets.

## The benchmark

Images of 64 × 64 pixels with 3 to 6 ellipses and rectangles, most of them touching or overlapping. The
network trains in the source domain only, and is scored in all five:

| Domain | What changes | What it tests |
|---|---|---|
| source | ellipses reddish, rectangles bluish, dark grey background | the training domain, on new scenes |
| swapped | the two colours are exchanged | does it use colour for the class? |
| inverted | dark objects of random colours on a light, striped background | contrast and texture |
| lowquality | objects barely brighter than the grey around them, blurred, noisy | faint, soft outlines |
| aerial | objects half the size, about three times as many, random colours | scale, which no augmentation here covers |

The baseline is a plain U-Net with the same heads and nearly the same size (517,367 parameters against
524,471), trained on the same scenes, styles and flips. Scores are panoptic quality (PQ), from 0 to 1:
an object counts when its mask overlaps the true one with an IoU above 0.5, and missed and invented
objects both lower the score. The *class-aware* score also asks for the right class; the
*class-agnostic* one only for the object. The one threshold, on the centre map, is chosen on held-out
source images, never on an unseen domain.

## Results

800 steps, 3 seeds, PQ class-aware / class-agnostic. *Unseen* is the mean of the last four columns.

| Model | Style augmentation | source | swapped | inverted | lowquality | aerial | **unseen** |
|---|---|---:|---:|---:|---:|---:|---:|
| plain U-Net | no | 0.87 / 0.87 | 0.00 / 0.83 | 0.00 / 0.00 | 0.02 / 0.04 | 0.01 / 0.01 | **0.01 / 0.22** |
| SF-InstUNet | no | 0.86 / 0.86 | 0.00 / 0.83 | 0.00 / 0.00 | 0.05 / 0.12 | 0.03 / 0.05 | **0.02 / 0.25** |
| plain U-Net | yes | 0.82 / 0.82 | 0.70 / 0.82 | 0.63 / 0.70 | 0.03 / 0.06 | 0.17 / 0.28 | **0.39 / 0.47** |
| SF-InstUNet | yes | 0.82 / 0.82 | 0.65 / 0.81 | 0.66 / 0.72 | 0.30 / 0.47 | 0.21 / 0.36 | **0.45 / 0.59** |

Class-aware *unseen* score of each seed: plain 0.38, 0.40, 0.38; SF-InstUNet 0.45, 0.46, 0.45 (both with
augmentation).

What the table says:

* **The shortcut is real.** Without augmentation both networks score 0.87 at home and 0.00 with the
  colours swapped, while still finding 0.83 of the objects: they see every object and name it by colour.
* **The augmentation does most of the work**: from 0.01 to 0.39 for the plain U-Net. The architecture alone
  (second row) does not fix the shortcut: colour can still go through the deep path.
* **The architecture and the agreement terms add 0.07** (0.12 class-agnostic), more than the spread
  between seeds. Nearly all of it comes from the lowquality domain, 0.30 against 0.03; on swapped colours
  the plain U-Net is slightly better.
* **Scale is not solved.** On aerial scenes both stay low: the augmentations change style, not size.
* It costs about 0.05 at home: a shortcut that works in the source domain is given up.

**Unknown objects.** With `data.unknown` random blobs are pasted into half of the training images as one
more class, "an object of no known class". Over 2 seeds it lowers the unseen score from 0.45 to 0.40
class-aware and leaves the class-agnostic one about the same (0.58), so it is off by default.

**How far these numbers go.** The unseen domains were drawn by the same hand that chose the
augmentations, and three of the four resemble them. The scenes hold two kinds of shape on a flat
background. The comparison does not separate the firewalls from the agreement terms or from where the
geometry heads are read, so the 0.07 belongs to the three together. And it is not a lead over other
architectures: in a comparison made outside this folder (its code is not here), YOLOv8n-seg, 3.3 M
parameters, trained from scratch on the same views, reached 0.45 / 0.51 on the unseen domains.

## The model in numbers

| | SF-InstUNet | plain U-Net |
|---|---:|---:|
| Parameters | 524,471 | 517,367 |
| Weights | 2.0 MB | 2.0 MB |
| Network at 480p (854 × 480), 4 threads | 0.29 s per frame | 0.28 s per frame |
| Grouping into objects at 480p | 0.10 s per frame | 0.10 s per frame |
| Working memory at 480p | +0.55 GB | +0.50 GB |
| The published run (800 steps and all scores), 1 thread | 14 minutes | 12 minutes |
| Peak memory of that run | 1.4 GB | 1.3 GB |

Measured on a 4-core cloud CPU (Intel Xeon at 2.1 GHz, PyTorch 2.16): medians of 9 calls at 480p, and four
training runs side by side, one per core. One run alone on all four cores takes 0.36 s per step instead of
0.95. The 480p figures are costs only: the network was trained at 64 pixels, and its accuracy at that
size was not measured.

## What a run records

Every run is recorded in [MLflow](https://mlflow.org), live while it trains:

![The MLflow page of the runs: the loss terms of four runs side by side](docs/images/mlflow-runs.png)

* **Before the first step:** every config value and the parameter count (parameters); the git commit, the
  CPU and the PyTorch version (tags).
* **While it trains:** the loss, each of its terms separately (`train/labels_...`, `train/agree_...`),
  the learning rate, the gradient norm and the speed every 10 steps; every 200 steps, the score on
  held-out source images (`val/...`) and a picture of what the network finds.
* **At the end:** the score in every domain (`final/...`), a picture for each, the checkpoint, every score
  at every threshold (`results.json`), wall time and peak memory.

The scores in the unseen domains come only at the end, on purpose: a curve of them would invite stopping
or tuning on what is meant to be unseen.

![Pictures of one run in the four unseen domains: images, true objects, objects found](docs/images/unseen-domains.png)

## What is not done yet

* **Real photos.** The goal is one network for forests, car parks, cities, landscapes and rooms. The
  [dataset guide](docs/dataset.md) says which photos to use, how to get them and under which licences: COCO
  2017 to train, and datasets from unseen domains to test. The code cannot read them yet. It also takes
  larger images (`model.aspp` adds the wider context they need; it runs, but no result here uses it) and
  probably a pretrained convolutional encoder.
* **Scale.** Training on several sizes is the obvious next experiment for the aerial domain.
* **Ablations.** Firewalls, agreement terms and the placement of the geometry heads, one at a time.

## References

* Ronneberger et al., 2015. U-Net: convolutional networks for biomedical image segmentation.
* Pan et al., 2018. Two at once: enhancing learning and generalization capacities via IBN-Net.
* Li et al., 2022. Uncertainty modeling for out-of-distribution generalization (DSU).
* Ouyang et al., 2021. Causality-inspired single-source domain generalization for medical image
  segmentation (GIN, IPA).
* Yang and Soatto, 2020. FDA: Fourier domain adaptation for semantic segmentation.
* Choi et al., 2021. RobustNet: improving domain generalization in urban-scene segmentation via instance
  selective whitening.
* Cheng et al., 2020. Panoptic-DeepLab (centres and offsets); Chen et al., 2017. Rethinking atrous
  convolution for semantic image segmentation (ASPP).
* Kirillov et al., 2019. Panoptic segmentation (PQ).

This project's own, and shown only on these scenes: the skip firewall as a whole, reading the geometry
heads before the full-resolution skip, and styling each object separately.

## How it was tested

Machine: the 4-core cloud CPU above, PyTorch 2.16, MLflow 3.19, Python 3.13.

* **Against the code before it.** This folder is a refactor of research scripts. On four configurations
  (SF-InstUNet with and without augmentation and with unknown objects, and the plain U-Net), 40 steps of
  the old and the new code end with bit-identical weights and scores.
* **The published runs.** Four of the twelve runs in the table (both models with augmentation, seeds 0
  and 1) were repeated in full with this code: every score in every domain equals the old code's to the
  last digit. The other eight come from the old code. The unknown-object result does too.
* **Unit tests with known answers** (47 tests, about a minute): perfect maps give back the objects they
  were made from; 30 and more objects in one image are all found; an object the class head misses is
  still cut out; a closed firewall removes a channel's gain and offset; the geometry heads get no
  gradient from the full-resolution skip; panoptic quality matches a case computed by hand; both networks
  overfit one batch, with gradients in every weight.
* **The recording.** Changing how often the run is logged and scored leaves the weights bit-identical; a
  crash is recorded as a failed run; the checkpoint gives back the recorded score; four runs started
  together on a new store all succeed (without the lock in `sfunet/tracking.py` three of four crashed).
  Runs were also recorded through an MLflow server.
* **The locked environment.** `uv sync --extra dev` from `uv.lock`, the smoke run and all 47 tests work in it.
  The long runs above used a pip environment with the same PyTorch and MLflow versions.
* **Not tested:** training on real images, a GPU, macOS and Windows, and a remote server with a password.
