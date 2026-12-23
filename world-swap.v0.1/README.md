# WorldSwap v0.1: every object of a street, replaced from another world

**Take a video of a car park and a forest as reference. The street lamps become trees, the cars become bears, the
benches become rocks, and everything new shares one light and one style. In real time on a CPU, with 3.4 million learned
weights, and without attention, transformers or diffusion.**

![Three street photos and what WorldSwap makes of them with a forest and with a savanna](docs/images/swapped.jpg)

*Left: photos the network never saw in training. Middle: the forest. Right: the savanna. The street lamp of the first row
is the example this project started from. The mistakes are left in on purpose: the stop sign, the train and half of the
double sign are still there, and where two poles stand close together two trees grow into each other. Photos: Flickr, via
COCO, [1](http://farm6.staticflickr.com/5297/5423117552_03ec730998_z.jpg) and
[2](http://farm9.staticflickr.com/8505/8541387897_fbf4b3050a_z.jpg) under CC BY-SA 2.0,
[3](http://farm4.staticflickr.com/3035/2569060763_a6f46a570d_z.jpg) under CC BY 2.0; changed as shown.*

This page explains how it works, why it is built this way, how the learned part is trained, what the training costs and
what it gave, including what did not work. The commands are in the [usage guide](docs/usage.md), and the choice of the
dataset in [`docs/dataset.md`](docs/dataset.md).

**Contents:** [The idea](#the-idea) · [The segmenter](#the-segmenter) · [What it learns from](#what-it-learns-from) ·
[Training in less time and memory](#training-in-less-time-and-memory) · [Results](#results) ·
[What did not work](#what-did-not-work) · [Limits](#limits) · [How it was tested](#how-it-was-tested) ·
[Licences](#licences) · [References](#references)

## The idea

The usual way to "replace the lamp with a tree" is to ask a generative video model to repaint the lamp. It is slow, it
needs billions of weights, and it takes the same decision again at every frame: which tree, how big, in what light. Every
new decision is a chance to disagree with the previous frame, and that disagreement is what we see as flicker.

WorldSwap takes each decision once, at the slowest pace that still works:

| Decision | Taken | How |
|---|---|---|
| what replaces a lamp | once per world | by comparing roles: height, shape, moves by itself, is alive |
| which tree this lamp gets | once per object | the one that covers the old silhouette best |
| where it stands, how big it is, in what light | every frame | measured and smoothed, never decided |

So a frame only *moves* things, and moving is cheap. The pipeline is

```
frame ─► segmenter ─► tracks ─► clean background ─► place and relight the sprites ─► new frame
         3.4 M weights           (remembered, not imagined)
                    └────────────── no learned weights from here on ──────────────┘
```

Two details carry most of the quality. **The background is remembered, not generated**: when a car moves, the asphalt
behind it is seen, stored and shown from then on; only what no frame has ever shown is guessed. And **a sprite is chosen
to cover**: what the tree hides does not need to be repainted at all.

"One common world" is not a wish but a data structure. All sprites are moved to the light of the same reference photo
when the world is built, and one table then moves them all to the light of the street. Nothing can come from elsewhere.

## The segmenter

Everything after it is arithmetic, so an object the segmenter does not see stays in the picture, and a class it was
never taught can never be replaced. It is the only part that learns.

It has the shape of **YOLOv8n-seg**, the smallest published real-time instance segmenter without an attention block
(YOLO11, 12 and 26 all contain one). It is written here in plain PyTorch, in about 200 lines, and checked against the
original: with the same weights, the class scores, the mask coefficients and the prototypes are equal, and the boxes
differ by at most 0.0001 pixels.

- **Backbone and neck**: 3×3 convolutions at strides 8, 16 and 32, and a path down and up again, so that a cell sees
  both detail and context.
- **Head**: each cell of the three grids says "an object of this class, with this box, and these 32 numbers".
- **Masks**: the network draws 32 maps ("prototypes") for the whole image, and the mask of an object is
  $\sigma(\sum_k c_k P_k)$ with its 32 numbers $c_k$. One dot product per object instead of one mask network per object:
  this is why ten objects cost as much as one.

| | |
|---|---|
| Weights, with our 30 classes | 3,397,802 |
| ... in backbone / neck / head | 1,272,656 / 986,880 / 1,138,266 |
| Attention, transformer or softmax-over-positions layers | none (a test checks it) |

## What it learns from

12,000 COCO photos of streets, with COCO's masks for people and vehicles and LVIS's masks *of the same photos* for the
things a car park is made of: lamps, poles, signs, bins, cones. COCO alone does not know what a street lamp is, so with
the usual checkpoints the very example this project started from cannot happen.

LVIS did not look for lamps in every photo. Where nobody looked, "no lamp in the labels" does not mean "no lamp", and
the loss has to stay silent there. That is one line of code and it decides whether lamps are learned or unlearned;
[section 4 of the dataset page](docs/dataset.md#4-the-trap-lvis-is-not-labelled-everywhere) has the theory.

The loss has the four parts of YOLOv8-seg: overlap of the boxes (CIoU), where exactly their sides are (a distribution
per side), the class, and the mask. Which cells answer for which object is decided at every step by how well they are
already doing, $\sqrt{\text{score}} \cdot \text{IoU}^6$, the best ten per object.

**A bug worth telling.** That product has a trap at the start of training. A predicted box that misses a small object
completely has IoU 0, so its metric is 0, so nobody answers for the object, so its box never improves. The loss looks
fine all along, because an object without an answer costs nothing. Learning one batch by heart showed it: after the
training, only 16 of its 99 objects had an answer. With the overlap floored at 0.01, 94 have one. This is why "learn a
few photos by heart" is a config here (`overfit.toml`) and not just advice.

## Training in less time and memory

One step with 16 images of 416 pixels, on 4 cores of a 2.1 GHz Xeon, no GPU. Each row keeps the savings above it:

| | time per step | memory above the 0.8 GB of the program |
|---|---:|---:|
| plain PyTorch | 1.51 s | 2.38 GB |
| + channels-last layout | 1.51 s | 2.35 GB |
| + bfloat16 | 0.92 s | 1.48 GB |
| + masks compared at 128 points per object | 0.56 s | 1.24 GB |
| + freed memory kept for the next step | 0.51 s | 1.30 GB |
| + frozen backbone (first part of a run from published weights) | 0.36 s | 0.77 GB |

**Three times as fast, in 55% of the memory**, and four times with a frozen backbone. What each one does:

- **bfloat16** halves every activation. This CPU has instructions for it (AMX). On one that has not it is slower than
  float32, so a run times both on its own network for a few seconds and takes the faster.
- **Masks at points.** The original loss draws the full mask of every answer, about ten per object, and compares each
  with the truth at every pixel of the box. But a *mean* over pixels can be estimated from a few of them without bias:
  $\mathbb E[\frac1n\sum_i \ell(p_i)] = \frac1{|B|}\sum_{p\in B}\ell(p)$ when the $p_i$ are uniform in the box $B$. So
  each object draws 128 well-spread points, shared by its answers. Measured on real batches: 3.4196 against 3.4204.
- **Memory kept.** By default the C library gives big blocks back to the system after each step and asks for them again,
  zeroed, at the next. Keeping them is free speed.
- **Frozen backbone.** With no gradient to compute, its activations are not stored: most of the memory of a step.
- **Small images first.** The cost of a step follows the pixels, and at the start the network learns coarse things that
  224 pixels show as well as 416. The schedule grows the images during the run.

The rest of the run was on the same diet. Photos are stored once as JPEGs at two sizes in a single file, so making a
batch decodes the smaller copy when that is enough (12.3 to 4.1 ms per image at 224 px, 14.8 to 7.8 at 416) and masks
stay polygons until the last moment. The 1.1 GB label file is read as a stream, in 1.2 GB of memory instead of 9.4. A
batch depends only on (seed, step), so a resumed run gives the same bits as one that never stopped.

## Results

**Training.** From the published COCO weights, 3,000 steps of 16 images on the 12,000 photos, in **24 minutes** on the 4
cores above, evaluation and checkpoints included, with a peak of 3.5 GB of memory. Scores on 1,000 other photos, AP50 is
the share of precision and recall at an overlap of one half, AP the stricter average up to 0.95:

| | before | after |
|---|---:|---:|
| mask AP, 416 px (the size it trained on) | 0.182 | **0.205** |
| mask AP50, 416 px | 0.292 | **0.336** |
| mask AP, 640 px (the size the video uses) | 0.211 | **0.233** |
| mask AP50, 640 px | 0.340 | **0.389** |
| ... the 8 new classes, 416 px | 0 | **0.237** |
| ... the 22 classes it knew, 416 px | 0.398 | 0.371 |

So the gain comes from the new classes, and the old ones paid a little for it. Bins (0.49), signs (0.34), cones (0.33)
and statues (0.31) are learned well in those 24 minutes. Poles (0.16) and street lamps (0.04) are not; see
[Limits](#limits). This is one run with one seed. A run from random weights with the same budget was stopped after 510
steps, at a mask AP of 0.004, so it says only that zero is far away.

**Video.** A car park of 768 × 432 pixels, 647 frames, same machine, everything in PyTorch and OpenCV:

| | median | 95% of the frames below |
|---|---:|---:|
| segment | 25.5 ms | 31.4 ms |
| track and choose | 0.7 ms | 1.6 ms |
| clean background | 7.2 ms | 8.7 ms |
| place and relight | 1.2 ms | 3.5 ms |
| **whole frame** | **35.1 ms** | 42.9 ms |

That is 28 frames per second. The video was filmed from high above, a view that COCO does not have, and it shows. People
and bicycles become bears, as they should. The car is taken for a barrel in its first half second and stays a bush. And
three things are replaced that should not be: a painted line becomes a tree for the last 6 seconds, another one a rock
for 2.7 seconds, and a shoe a small rock for less than a second.

**Sure enough to replace?** The network answers with the overlap it expects. A car may say 0.8; a pole four pixels wide,
where one pixel of error halves the overlap, says 0.3 at its best. One threshold for all therefore silences exactly the
lamps and poles. So each class gets its own, measured on the validation photos at the end of the training (the best
F0.5 score, which counts a thing made up as four things missed), and an unsure object is replaced only after a few
frames agree.

## What did not work

- **`torch.compile`**: 82 seconds of compilation for each image size, and then no faster (0.36 to 0.43 s per step
  against 0.32 to 0.44) with 0.25 GB more. Left out.
- **Channels-last alone**: no gain in float32, as the table shows. It stays because bfloat16 kernels want it.
- **Background worker processes on a CPU**: the step uses all the cores and waits for the slowest, so a worker that
  borrows one slows all of them. Batches are made between two steps, by threads. With a GPU, workers are used.
- **One learning rate for all, from published weights.** The first real run looked healthy: the loss went down. But the
  mask AP on the MLflow page went down with it, from 0.182 to 0.099 in 1,000 steps. Seven runs of 240 steps found why
  (400 validation photos, one seed each; mask AP at the end, 0.167 at the start):

  | run | mask AP |
  |---|---:|
  | one rate of 3e-4 | 0.119 |
  | the same, and batch norms keep the published statistics (so do all the rows below) | 0.122 |
  | ... with larger, whole photos instead of mosaics | 0.107 |
  | ... with the original rule for objects without an answer | 0.132 |
  | ... with one rate of 3e-5 | 0.167 |
  | ... with 1e-4, and 1e-3 for the last class layers | 0.168 |
  | ... with **3e-5, and 1e-3 for the last class layers** | **0.182** |

  The reason is in how Adam works. It divides each gradient by its own recent size, so every weight moves by about the
  learning rate at every step, *however small its gradient is*. Published weights sit in a good spot where gradients are
  small; Adam still shakes them by 3e-4 per step, which is 5% of a typical weight (median 0.0057). The last class layers
  have the opposite need: eight of their thirty outputs start from nothing. Two rates solve what one cannot.
- **A small network to fill unseen background** (142,000 weights, from the prototype): 0.8 dB better on photos, but
  blurry where the plain method keeps the texture. Left out; the background memory makes it rarely matter.

## Limits

- **It repaints, it does not imagine.** Sprites are flat pictures: a bear glides instead of walking, and a camera that
  circles around an object will show it.
- **The segmenter decides what exists.** Street lamps are the weak spot, for two reasons that can be measured. Half of
  them are thinner than 8 pixels at the training size, less than one cell of the finest grid. And LVIS is not consistent
  about what is a lamp and what is a pole, so the network calls most large lamps "pole". For the forest that is the same
  thing, both become trees. Of the validation lamps taller than 90 pixels, 72% are found as something that becomes a
  tree if every weak answer is believed, and 42% with a score above 0.15, the threshold of lamps (box overlap above
  0.3, photos at 640 pixels). Training at 640 pixels, or on
  [photos of your own camera](docs/dataset.md#7-make-it-match-your-camera), is the next thing to try.
- **It learns from labels**, unlike everything else in this repository ([`AGENTS.md`](../AGENTS.md), section 3). Naming
  a street lamp is supervised by nature. The runtime after it uses none.
- **Training was only tried on a CPU.** The GPU path exists (device, precision, workers, pinned memory) and is untested.
- It was not compared with any generative system.

## How it was tested

93 tests on synthetic data, in about a minute. The ones that carry the most weight:

- the weight count is the published one, and a frozen, fused or averaged copy gives the outputs it should;
- mask AP equals the official COCO code's on 80 random photos with 335 detections, to the 16th digit (checked by hand,
  since the test suite does not depend on `pycocotools`);
- the boxes and masks of a batch agree after every crop, zoom and mirror, and an object lands on its own pixels;
- a class nobody looked for changes the loss by exactly zero;
- a run interrupted in the middle of a step and resumed ends with the same weights, bit for bit;
- the background behind an object that walked away is the true one;
- the video part gives the same pixels as the prototype it was ported from: 120 frames, none different (once, by hand).

A real run was also stopped with Ctrl-C and resumed, on real photos with bfloat16 and a frozen backbone: same bits.

## Licences

- **Published weights.** `yolov8n-seg.pt` is AGPL-3.0, or a paid licence from Ultralytics. Weights trained from it start
  from theirs, so treat them the same way: before you publish or sell something built on them, read that licence, or
  train from random weights (`street.toml`). The code here is not theirs and does not import their package.
- **Labels** of COCO and LVIS: CC BY 4.0. **Photos**: each has its own Flickr licence; they are downloaded, never
  redistributed, except for the three openly licensed ones in the picture above.
- **Worlds**: the forest and the savanna are cut from photos under CC BY 2.0 and CC BY-SA 2.0. Their recipes name the
  source of each one; name the photographers when you publish a result. The picture above is CC BY-SA 2.0 for that reason.

## References

- Jocher et al., [YOLOv8](https://github.com/ultralytics/ultralytics), 2023. Bolya et al.,
  [YOLACT](https://arxiv.org/abs/1904.02689), 2019: masks as combinations of prototypes.
- Feng et al., [TOOD](https://arxiv.org/abs/2108.07755), 2021: task-aligned assignment. Li et al.,
  [Generalized focal loss](https://arxiv.org/abs/2006.04388), 2020: box sides as distributions. Zheng et al.,
  [Distance-IoU loss](https://arxiv.org/abs/1911.08287), 2020.
- Kirillov et al., [PointRend](https://arxiv.org/abs/1912.08193), 2020: mask losses at sampled points.
- Gupta et al., [LVIS](https://arxiv.org/abs/1908.03195), 2019: federated labels, repeat-factor sampling. Lin et al.,
  [Microsoft COCO](https://arxiv.org/abs/1405.0312), 2014.
- Tan and Le, [EfficientNetV2](https://arxiv.org/abs/2104.00298), 2021: growing the images during training.
- Casiez et al., [1€ filter](https://gery.casiez.net/1euro/), 2012: smoothing that does not lag.
