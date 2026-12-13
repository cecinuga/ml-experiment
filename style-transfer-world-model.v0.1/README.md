# STWM: a style transfer world model that fits on a CPU

**Restyle a video after one painting, with no labels, no paired examples, no attention layers, and
only 1.3 million trained weights.**

STWM (Style Transfer World Model) takes a video clip and a single image of a painting, and re-renders
the clip so that its colours and textures follow the painting, frame after frame. Most of it is not
learned at all: a frozen, openly available image encoder turns frames into feature maps, a formula
from optimal transport moves those features toward the painting's, and a small decoder, the only
part trained here, turns them back into pixels. One knob, α, slides the result from the input
(α = 0) to the painting's statistics (α = 1).

![Four frames of a test clip, above, and the same frames restyled after a painting, below](docs/images/result-paragliding.jpg)

*Top: four frames of a test clip the model never saw during training. Bottom: the same frames
restyled at α = 0.6 after the painting on the left (Jean Hey, "Saint John the Evangelist", a
fragment from "Christ Carrying the Cross"). Video: DAVIS 2017. Painting: Art Institute of Chicago,
public domain.*

This page is the story of the model: what it does, why it is built the way it is, what it costs, how
its training looks, and where it still falls short. It ends with how the published run was trained
and how to reproduce it. The commands themselves live in the [usage guide](docs/usage.md).

**Contents:** [The idea](#the-idea) · [Why build it this way](#why-build-it-this-way) ·
[How it works](#how-it-works) · [The model in numbers](#the-model-in-numbers) ·
[Watching it train](#watching-it-train) · [What works and what does not (yet)](#what-works-and-what-does-not-yet) ·
[Where it goes next](#where-it-goes-next) · [References](#references) ·
[How it was trained, and how to reproduce it](#how-it-was-trained-and-how-to-reproduce-it)

## The idea

Style transfer on a single image is a solved party trick. On video it is still hard, for one reason:
**time**. Stylise each frame on its own and the brush strokes and colour patches jump around from
one frame to the next, because nothing ties frame 10's strokes to frame 11's. The usual fixes are
heavy: optical flow to warp the previous output, temporal losses during training, or a large
generative video model.

STWM starts from a different framing, borrowed from the world models of LeCun's JEPA line of work:
encode the world into a latent space where things are easier to manipulate, act on the latents, and
decode. If the latent space is good and the action on it is simple enough, coherence over time can
come out of the maths instead of being bolted on. In STWM the "action" is a style transfer, and it is
as simple as an action can be: one affine map, the same for every pixel of every frame.

## Why build it this way

The design follows from a short list of constraints, each with a reason:

* **No attention, convolutions only.** Cost grows linearly with the number of pixels, the model runs
  at any resolution, and a convolution treats every position the same way, so a texture that moves
  with the scene is rendered the same way wherever it goes.
* **No supervised learning and no paired data.** Nobody has "this video, painted like that" pairs at
  scale, and synthetic pairs made by another stylisation model would only teach STWM to imitate that
  model. Everything that is learned is learned by reconstruction: the target is always the input
  itself.
* **Not autoregressive.** An output frame depends on input frames only, never on earlier output
  frames, so an error cannot snowball through the clip.
* **As little training and as few weights as possible.** Reuse open weights; replace a learned module
  with closed-form maths wherever the maths solves the problem. The whole thing must train and run on
  an ordinary CPU.
* **Coherent over time by construction**, not by a temporal loss added afterwards.

**Where this version sits.** The research behind STWM laid out four ways to do the transfer step,
ordered by how much they learn: a closed-form transport map (this version); minimising a content +
style + time energy at inference; a small convolutional predictor with a strength knob; a
convolutional flow-matching model. The closed-form map goes first because it needs the least data
and training, and it answers the question all the others depend on: **does a frozen, self-supervised
latent space carry style at all?**

**The original two-term idea.** The starting proposal was to train a model that keeps as much of the
video's content and as much of the painting's style as possible, with a weight between the two chosen
at inference. It turns out that, if style is described by feature statistics, that trade-off has an
exact solution that needs no training at all. That solution is the heart of STWM, and the
[transfer section](#2-the-transfer-optimal-transport-in-closed-form) derives it.

## How it works

![STWM architecture: encoder, transport map, decoder and colour finish](docs/images/stwm-architecture.svg)

The clip goes through the pipeline twice. In the first pass the frozen encoder E reads every frame
and the clip's latent statistics are collected; the painting goes through the same encoder. From the
two sets of statistics the transport map is fitted, once for the whole clip. In the second pass every
frame's latents are moved by the map, the causal decoder D renders them, and a final colour map in
Lab space finishes the palette.

Only the transfer step and its multi-band experiment are specific to this version. The encoder, the
decoder, the transport formula, the colour finish, the data handling, the scores and the training
stages are shared with later versions in one common package, [utils](../utils), so that a fix or a
speed-up there reaches every version at once, and a checkpoint trained here works in the next one.

### 1. The encoder: frozen, self-supervised and colour-aware

A world-model latent space has to come from somewhere, and training one from scratch is the
expensive part (about 34 CPU-hours for the encoder alone, by our estimate). So STWM reuses one,
frozen, and only trains what has no open-weight equivalent: the decoder for that latent space.

Which encoder? Three requirements decide it:

1. **No attention:** a convolutional network.
2. **Self-supervised:** no labels anywhere in the pipeline, not even in the pretraining.
3. **Not colour-invariant.** A self-supervised encoder learns to ignore whatever its training
   augments. Most contrastive and joint-embedding models (SimCLR, DINO, VICReg, LeJEPA's recipe) use
   strong colour jitter and greyscale, so they learn to throw away exactly the palette that style
   transfer needs.

ConvNeXt-V2 pretrained as a **fully convolutional masked autoencoder (FCMAE)** meets all three: it is
convolutional, it learned by filling in masked patches of images, and masked-autoencoder training
only crops and flips. STWM keeps its first two stages: 1.24 million parameters that turn a frame into
192 feature channels at 1/8 of the resolution, with a receptive field of about 220 pixels. That is the
same regime as VGG's relu4_1, the layer most arbitrary-style-transfer methods read, without VGG's
supervised ImageNet training.

Two alternatives were kept as comparisons: a ResNet-50 trained with VICReg (the joint-embedding method
of LeCun's JEPA position paper, closer in spirit but colour-jittered in pretraining), and STWM's own
convolutional encoder trained from scratch as a JEPA world model, the fallback if the frozen encoder
had turned out to drop painted appearance. It did not (see [Watching it train](#watching-it-train)).

### 2. The transfer: optimal transport in closed form

Treat every latent vector of the clip (every position of every frame) as a sample, and describe the
clip by a Gaussian with mean $\mu_c$ and covariance $\Sigma_c$; do the same for the painting,
$\mu_s, \Sigma_s$. Mean and covariance of deep features are a classic description of style: they say
which features are present and which ones appear together, but not where. The map that turns the
first distribution into the second while moving the vectors as little as possible (the Monge map of
optimal transport) is, for Gaussians, affine:

$$T(z) = \mu_s + A\,(z - \mu_c), \qquad A = \Sigma_c^{-1/2}\left(\Sigma_c^{1/2}\,\Sigma_s\,\Sigma_c^{1/2}\right)^{1/2}\Sigma_c^{-1/2}$$

**The knob is a trade-off, solved exactly.** STWM moves every vector part of the way,
$T_\alpha(z) = (1-\alpha)\,z + \alpha\,T(z)$, along the straight transport path. This is not an
arbitrary blend. Measure the content lost as how far the latents moved, and the style missed as the
squared Wasserstein distance still left to the painting. If the full distance is $W$, then along the
path the content cost is $\alpha^2 W^2$ and the style cost is $(1-\alpha)^2 W^2$. Minimising
"content + λ · style" over *every possible* map lands exactly on this path, at

$$\alpha = \frac{\lambda}{1+\lambda}.$$

So the original two-term idea (keep the content, take the style, weigh the two at inference) is
solved in closed form, with zero weights, in a world where style is Gaussian feature statistics.

**Why it is coherent for free.** $T_\alpha$ is one affine map applied identically at every position of
every frame. Motion between frames moves latent vectors around, mixing neighbouring positions with
weights that sum to one; the map mixes channels. The two operations commute: transporting a moved
frame is the same as moving a transported frame. So if the video's latents move coherently, the
stylised latents move coherently too. No optical flow, no temporal loss.

**Why one map per clip, not per frame.** A single frame at 256 pixels gives about a thousand latent
vectors to estimate a 192 × 192 covariance: the estimate is noisy, so a per-frame map would wobble and
the colours would pump. Pooling the whole clip gives hundreds of thousands of samples and one steady
map. A small ridge (a constant added to every variance) keeps near-empty directions from being
amplified.

### 3. The decoder: the only part that learns

![How the decoder learns: frozen encoder, latent noise, decoder, reconstruction loss](docs/images/stwm-decoder-training.svg)

D turns the 1/8-resolution latents back into frames. It learns by reconstruction, which needs no
labels: encode a clip with the frozen encoder, decode it, compare with the clip.

* **Causal, but not autoregressive.** Each decoder block also reads its own features from the
  *previous frame's latents*, never the previous *output*. That is a temporal convolution over
  inputs: it lets D keep a texture steady from one frame to the next, and an error in frame t cannot
  feed back into frame t + 1. For the first frame, "previous" is the frame itself, so a still image
  is just a video that does not move.
* **Noisy latents in training.** The transport map moves latents away from anything the encoder
  produces on real images. Adding noise to the latents during training (up to 0.3 standard
  deviations) teaches D to render such moved latents cleanly.
* **The loss:** pixel error (L1), plus 0.2 × a structural term (1 − SSIM) that punishes blur L1
  forgives, plus 0.1 × the distance between the encoder's features of the output and of the input.
  The last term is a perceptual loss measured with the frozen encoder itself, so there is no VGG and
  no supervised network anywhere.
* **The data:** short clips of real video and, 30% of the time, paintings moved by a synthetic camera
  (pan, zoom, rotation and a slow elastic warp), so D learns to draw painted textures and keep them
  steady while they move. No colour or blur augmentation, for the same reason as the encoder choice.
* **Motion-friendly details:** normalisation over the channels of each position only (BatchNorm or
  GroupNorm would make a pixel depend on the rest of the frame, a source of flicker), mirrored
  borders, and bilinear upsampling instead of transposed convolutions (no checkerboard patterns).

### 4. The colour finish

The latent map moves colour too, but not exactly to the painting's palette. A last step applies the
same Gaussian transport idea in three dimensions, to pixel colours in Lab space (the
Monge-Kantorovich linear colour transfer): 12 numbers, fitted once per clip from the decoded clip and
the painting, blended by the same α. One global map per clip, so it cannot add flicker either.

### An experiment: multi-band transfer

One Gaussian per clip describes how features co-vary at a position, but not at which *scale* they
vary, so a painting's broad patches and its fine strokes end up pooled together. The classic answer
from texture synthesis is to match statistics band by band. STWM has an optional mode that does this:
it encodes blurred copies of the frames and of the painting, splits the latent into frequency bands
(the differences between blur levels), fits one transport map per band, and sums the moved bands
before the decoder. The bands add up to the plain latent, so α = 0 is still the input and the
coherence argument holds band by band; the price is one more encoder pass per band.

On real clips it changes the output less than expected. The mean shift, about half of the whole
latent move, is the same with or without bands; the colour finish pins the palette either way; and
because blur bands are strongly anti-correlated, matching each band alone misses the covariance
between them. What does change is mostly the placement of large colour patches, not finer
brushwork. Better variants (a separate α per band, or one joint map over all bands) are on the list
in [Where it goes next](#where-it-goes-next).

## The model in numbers

Every module, its size, and the memory it needs. Working memory was measured on a 480p frame
(848 × 480) in 32-bit floats on a CPU: it is the peak extra RAM a step needs on top of the loaded
model.

| Component | Role | Parameters | Weights in RAM | Working memory at 480p | Learns from data? |
|---|---|---:|---:|---|---|
| **E**, encoder | frames and painting → 192 channels at 1/8 resolution | 1,241,088 | 4.7 MB | 0.39 GB per batch of 2 frames | no: frozen open weights (ConvNeXt-V2 Tiny, FCMAE, stages 0-1) |
| Latent standardisation | per-channel mean and spread of E's features | 384 numbers | 1.5 KB | none | measured once, before training |
| **T_α**, transport map | moves latents toward the painting | 0 learned; 37,248 numbers fitted per clip | 0.3 MB | 0.04 GB to fit, 0.10 GB per 2 frames to apply | no: closed form |
| **D**, decoder | latents → frames, causal | 1,267,459 | 4.8 MB | 0.25 GB per frame, plus 0.09 GB carried to the next frame | **yes: the only training** |
| Colour finish | Lab colour map | 0 learned; 12 numbers per clip | < 1 KB | 0.31 GB (8 frames at a time) | no: closed form |
| Latent cache | the clip's latents between the two passes, half precision | none | | 2.3 MB per frame, capped at 1 GB (about 440 frames) | |
| **Total** | | **2.51 M** | **9.6 MB** | | **1.27 M trained (51%)** |

What that means in practice:

* **Stylising**, end to end at 480p: about 1.7 GB of RAM at peak for a 24-frame clip and 2.2 GB for 96
  frames, of which about 1 GB is the deep-learning runtime and the loaded model. A 70-frame 480p clip
  takes about a minute and a half on a desktop CPU.
* **Training** the decoder at the default settings (8 clips of 4 frames per step, 128-pixel crops):
  about 3.6 GB of RAM, 4.4 GB at peak. The decoder's weights plus its optimiser state are only 19 MB;
  the rest is activations kept for the backward pass. 20,000 steps took 19 hours on a desktop CPU,
  with no GPU.
* **On disk:** the trained checkpoint is 15 MB (the decoder, its optimiser state and the latent
  statistics). The encoder's open-weight file, about 110 MB, is downloaded once from the Hugging Face
  hub; STWM uses only its first two stages.
* **Optional modules,** not needed for stylising: a next-latent predictor (2.30 M parameters) that
  probes how predictable the latent space is, the world-model test; the from-scratch JEPA encoder
  (3.48 M), the fallback; and the VICReg ResNet-50 alternative cut at the same depth (1.44 M).

## Watching it train

Training is watched live in **trainboard**, a small local dashboard that lives in this repository
([training-dashboard](../training-dashboard)) and is shared with other experiments. The
screenshots below come from the published 20,000-step run (hardware panels left out).

**The losses.** What the optimiser minimises, measured on training batches. Most of the gain
comes in the first 3,000 to 5,000 steps; after that the curves keep improving slowly. The final pixel
error of 0.028 is about 7 grey levels out of 255.

![trainboard: training loss, L1 pixel error, SSIM and feature distance over 20,000 steps](docs/images/trainboard-losses.png)

**Validation.** Every 250 steps the decoder reconstructs held-out clips and held-out paintings. This
is the panel that answers the project's first question. Held-out paintings reconstruct *better* than
held-out video (29.1 dB against 27.7 dB), so the frozen encoder keeps painted appearance: its feature
statistics can carry style. The PSNR lost when the latents are perturbed stays at 0.6 dB, so moved
latents still decode cleanly. And the frame-to-frame change of the output stays below the input's
(0.85), so the decoder adds no shimmer of its own; it slightly smooths.

![trainboard: validation PSNR and SSIM on video and paintings, PSNR gap, noise drop, frame-to-frame change](docs/images/trainboard-validation.png)

**The gates.** Each stage of the project defines pass/fail checks, shown with their value and
threshold. Both decoder gates pass with a wide margin.

![trainboard: the two decoder gates, both passing](docs/images/trainboard-gates.png)

**The STWM preview.** Every 500 steps a held-out clip is stylised with a held-out painting by the
decoder as it is at that moment, and scored: the share of the colour distance to the painting that
the latent transport alone closes (0.80, before the colour finish) and how well the edges of the
input survive (0.58, against a target above 0.5).

![trainboard: share of colour distance closed and edges kept, over training](docs/images/trainboard-stwm-preview-metrics.png)

![trainboard: STWM preview at the last step, a held-out painting and a toy-train clip stylised at α = 0.3, 0.6 and 1](docs/images/trainboard-stwm-preview-samples.jpg)

*The preview at the last step. Left: the held-out painting. Rows: the input clip, then the clip
stylised at α = 0.3, 0.6 and 1, decoded without the colour finish. As α grows the clip takes the
painting's warm browns and softer texture, while the train and the rails stay in place.*

## What works and what does not (yet)

The project defines its success as gates, so here they are, all together:

| Stage | Gate | Why it matters | Result |
|---|---|---|---|
| decoder | PSNR(held-out video) − PSNR(held-out paintings) < 3 dB | the encoder keeps painted appearance | **pass**: −1.4 dB |
| decoder | PSNR lost with latent noise of 0.2 < 2 dB | moved latents decode cleanly | **pass**: 0.64 dB |
| stylising | flicker ≤ 1.3 for every test pair | the output is about as steady as the input | **fail**: 2.3 to 3.2 at α = 0.6 |
| stylising | edges kept ≥ 0.5 | content survives | **pass**: 0.76 to 0.90 |
| stylising | each output is closest to its own painting | the style really comes from the reference | not measured yet |

Flicker is measured as the error left after warping each output frame onto the next one with the
input's motion, relative to the same error on the input itself, after normalising contrast: 1.0 means
"as steady as the input". For scale, doubling the contrast of a clip scores about 1.1, and adding
fresh noise to every frame scores above 1.6. On the two test pairs scored so far (new clips and new paintings, at
α = 0.6):

| Test clip × painting | Flicker (gate ≤ 1.3) | Edges kept (gate ≥ 0.5) | Colour distance closed |
|---|---:|---:|---:|
| paragliding × Jean Hey, "Saint John the Evangelist" | 3.23 | 0.76 | 0.59 |
| night race × Sanford Robinson Gifford, "Cows in a Pond at Sunset" | 2.31 | 0.90 | 0.80 |

**So the central promise, coherence for free, holds only in part.** The decoder on its own adds no
flicker (it reconstructs clips with *less* frame-to-frame change than the input), yet stylised clips
flicker two to three times more than the input, and more as α grows (2.2 at α = 0.3, 3.2 at 0.6,
5.0 at 0.9 on the paragliding clip). The commuting argument is exact for the map itself, so the
likely culprits are elsewhere. Two hypotheses, not yet tested: the map *stretches* directions in which
the painting varies more than the video, and small frame-to-frame jitter in those directions gets
amplified with it; and the encoder's stride-2 downsampling has no anti-aliasing blur, so sub-pixel
motion changes its features by more than a sub-pixel amount, and the map then magnifies that change.

Two limits are structural rather than bugs:

* **Style here is second-order statistics of 8-pixel cells.** Brush strokes larger than a latent cell
  are out of reach by construction, and a pointwise map cannot add new brushwork, only re-colour and
  re-texture what is there. Multi-band transfer was meant to help with scale; so far it barely
  does.
* **The output is softer than the input.** 27.7 dB of reconstruction PSNR reads as "slightly soft";
  everything STWM renders goes through that decoder.

## Where it goes next

* **Find where the flicker comes from**, then fix it at the source: shrink the map toward the
  identity in directions with little content variance, or give the encoder anti-aliased
  downsampling.
* **Run the full evaluation** on every test clip and painting, including the reference-swap test.
* **Make multi-band transfer count:** a separate α per band (the fine bands strong, the coarse base
  weak), or one joint map over all bands so the cross-band covariance is matched too.
* **Climb the ladder:** if Gaussian statistics stay too weak a description of style, the next rung
  minimises a content + style + time energy at inference, still without training, and the one after
  learns a small convolutional predictor with the same strength knob.

## References

* LeCun, *A Path Towards Autonomous Machine Intelligence* (2022): the JEPA world-model framing.
* Balestriero and LeCun, *LeJEPA* (2025), and Maes et al., *LeWorldModel* (2026): SIGReg and the
  two-term JEPA world model used by the from-scratch fallback encoder.
* Woo et al., *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders* (2023): the
  FCMAE encoder.
* Bardes, Ponce and LeCun, *VICReg* (2022): the alternative encoder.
* Mroueh, *Wasserstein Style Transfer* (2020), and Li et al., *Learning Linear Transformations for Fast
  Image and Video Style Transfer* (2019): Gaussian transport as style transfer, and why linear maps
  suit video.
* McCann, *A Convexity Principle for Interacting Gases* (1997): the straight interpolation path
  between distributions.
* Pitié and Kokaram, *The Linear Monge-Kantorovitch Linear Colour Mapping for Example-Based Colour
  Transfer* (2007): the colour finish.
* Heeger and Bergen, *Pyramid-Based Texture Analysis/Synthesis* (1995), and Portilla and Simoncelli,
  *A Parametric Texture Model Based on Joint Statistics of Complex Wavelet Coefficients* (2000):
  matching statistics band by band, and what that misses.
* Zhang, *Making Convolutional Networks Shift-Invariant Again* (2019): blurred downsampling.
* Pont-Tuset et al., *The 2017 DAVIS Challenge on Video Object Segmentation* (2017): the videos.
  The Art Institute of Chicago's open-access collection: the paintings.

## How it was trained, and how to reproduce it

### The data

| Set | What | Size |
|---|---|---|
| Training videos | 60 clips from DAVIS 2017 at 480p: the 12 calmest clips first, then the next 48 in alphabetical order. About 4,250 frames, roughly three minutes of video at 24 fps, stored one JPEG per frame so no video codec adds flicker of its own. 2 clips are held out for validation. | 654 MB |
| Training paintings | 600 paintings from the Art Institute of Chicago's open-access API, only works marked public domain (CC0 images) and of type "Painting", 843 pixels wide. 10% (60) are held out for validation. | 158 MB |
| Test set | 6 more DAVIS clips (motocross jump, motorbike, night race, paragliding, paragliding launch, parkour) and 12 more paintings, none of them in the training data. Only the final scoring reads them. | 57 MB |

For training, frames are cached with a short side of 256 pixels and paintings with a short side of
320. In the published run the 12 calm clips were read twice (also from an older folder of a previous
experiment in this repository), so they were sampled about twice as often as the other clips; a
fresh setup does not do this.

### The run

* **What is trained:** the decoder only, from scratch. The encoder is frozen, and the per-channel
  latent statistics are measured once on training data before the first step.
* **Batches:** 8 clips of 4 frames per step (32 frames), random 128-pixel crops shared by the frames of
  a clip, a random zoom between 0.6 and 1, a frame stride of 1 or 2, random horizontal flips and time
  reversal; 30% of the clips are paintings moved by the synthetic camera.
* **Optimisation:** 20,000 steps of AdamW, learning rate 0.001 with 500 warm-up steps and then cosine
  decay to 5%, weight decay 0.01, gradients clipped at norm 1, latent noise drawn uniformly up to 0.3,
  loss weights 1 (L1), 0.2 (1 − SSIM) and 0.1 (feature distance), random seed 0.
* **Checkpoint selection:** validation every 250 steps; the kept checkpoint is the one with the best
  mean of video and painting PSNR (28.4 dB, at step 19,250).
* **Time and memory:** 18 hours 58 minutes on a desktop CPU with no GPU, at most 4.4 GB of RAM.

### What you should get

At the end of training: validation PSNR about 27.7 dB on video and 29.1 dB on paintings, SSIM about
0.84 on both, both decoder gates passing, and in the preview about 80% of the colour distance closed
with about 0.58 of the edges kept. Stylising the two test pairs above at α = 0.6 should give scores
close to the ones in the table in [What works and what does not](#what-works-and-what-does-not-yet).

### Reproducing it, step by step

1. **Set up** the Python environment of this folder (PyTorch for CPU by default; a GPU works too).
   The encoder's weights are fetched from the Hugging Face hub the first time they are needed.
2. **Check the plumbing** with the two-minute smoke configuration, which trains on procedural data
   with random encoder weights: it fills the dashboard and proves every stage runs, and learns
   nothing useful.
3. **Download the data** into the repository's shared `datasets/davis` folder: 60 DAVIS clips and
   600 paintings for training, then the test set (6 clips, 12 paintings) with the training material
   excluded, so no clip or painting is in both.
4. **Open the dashboard and train the decoder** with the default configuration. Within a few hundred
   steps the validation PSNR should pass 20 dB; it reaches 25 dB around step 2,750 and 27 dB around
   step 8,500.
5. **Stylise the test clips** at α = 0.6 with their test paintings, and run the evaluation over every
   test pair, then compare with the numbers above.

The exact commands for each step are in the usage guide, under
[Reproducing the published run](docs/usage.md#reproducing-the-published-run). Expect small
differences: the paintings come from a live museum API, so a later download may return a slightly
different set, and CPU training is not bit-for-bit deterministic.

**Licences.** The encoder's FCMAE weights are CC-BY-NC 4.0 (research use). DAVIS is for research use.
The paintings are public domain (CC0 images from the Art Institute of Chicago).
