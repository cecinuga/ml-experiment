# My Machine Learning Experiments

This is my personal repository for machine learning experiments. Each one starts from a question, gets its own folder, and
is written up with what worked and what did not. These are research prototypes, not libraries or products.

Most of them share a few constraints: everything is trained in PyTorch, has to be small enough to run on a desktop CPU,
and uses a classical algorithm instead of learned weights wherever one does the job.

## Technologies

| Technology | What it is used for |
|---|---|
| Python | everything |
| [PyTorch](https://pytorch.org) | models, losses and every training run, with torchvision for some pretrained networks |
| [MLflow](https://mlflow.org) | recording and watching training and evaluation runs |
| NumPy, SciPy, scikit-learn | the classical algorithms that stand in for learned weights: matching, distance transforms, clustering |
| OpenCV | reading pictures and video, optical flow |
| [timm](https://github.com/huggingface/pytorch-image-models) | the frozen ConvNeXt-V2 encoder of the STWM versions |
| [uv](https://docs.astral.sh/uv/) | one environment and lock file per experiment |
| pytest | tests on synthetic data with known answers |

Not every experiment uses all of them: each folder's `pyproject.toml` lists its own.

## Experiments

| Experiment | The question |
|---|---|
| [STWM v0.1](style-transfer-world-model.v0.1) | Can a video take the style of one painting on a CPU, without labels? |
| [STWM v0.2](style-transfer-world-model.v0.2) | Can each thing in the video take its own piece of that style? |
| [Semantic STWM v1.0](semantic-style-transfer-world-model.v1.0) | Can each object become its analogue in another world? |
| [WorldSwap v0.1](world-swap.v0.1) | Can every object of a street video be swapped for one from a forest, in real time? |
| [World transfer models](world-transfer-model) | Can two small networks redraw a whole scene with another world's entities? |
| [World Transfer Model v0.2](world-transfer-model.v0.2) | Does the World Transfer Model architecture hold up on real photos? |
| [SF-InstUNet v0.1](domain-generalizable-segmentation.v0.1) | Can a U-Net keep segmenting when the look of the images changes? |
| [Semantic image morphing](semantic-image-morphing) | Can a car turn into a dog by walking through a VAE's latent space? |
| [Semantic image morphing v0.2](semantic-image-morphing.v0.2) | Can any object take the look of another one and keep its own shape? |

The numbers below are a snapshot. Each folder's README has the full results, their setup and their limits.

### [STWM v0.1](style-transfer-world-model.v0.1): style transfer for video

A frozen image encoder turns frames into features, a closed-form optimal transport map moves them toward the painting's
statistics, and a small decoder (1.3 million weights, the only trained part) turns them back into pixels.

- **Tracks:** reconstruction quality (L1, SSIM, PSNR), flicker, how many edges survive and how close the colours get.
- **So far:** the decoder passes its gates, but the flicker gate fails.

### [STWM v0.2](style-transfer-world-model.v0.2): style transfer entity by entity

Splits the clip and the painting into entities, regions that hang together in latent space, matches them and moves each
one with its own map. The decoder is the one of v0.1.

- **Tracks:** how well the entities match what people see as objects (BSDS500 covering), and what per-entity styling
  costs in flicker.
- **So far:** the grouping passes its gate (0.573), flicker is still too high.

### [Semantic STWM v1.0](semantic-style-transfer-world-model.v1.0): changing what things are

Keeps each object's place and outline, removes the detail that says what it is, and lets a convolutional generator write
new detail that belongs to the reference's world, so that a street lamp in a forest becomes a tree.

- **Tracks:** how well the generator rebuilds its input, how close the output gets to the target world, how much the
  content drifts and how the adversarial critics behave.
- **So far:** the first training run was stopped halfway and failed: the critics won and content turned into texture.

### [WorldSwap v0.1](world-swap.v0.1): real-time object replacement

A small segmenter trained with labels finds the objects. Everything after it has no learned weights: tracking, a
background remembered from earlier frames, and sprites placed and relit from the reference world.

- **Tracks:** the segmenter's mask AP, and the time each stage takes per frame.
- **So far:** mask AP 0.205 at 416 px, 35 ms per 768×432 frame on 4 CPU cores. Street lamps are the weak spot.

### [World transfer models](world-transfer-model): two proposals, one test

A car becomes the other world's carriage because both serve the same purpose. *Token WTM* redraws the scene entity by
entity, *Field WTM* redraws it in one pass. Both are tested on drawn worlds, where the right answer is known.

- **Tracks:** pixel error on and off the objects, shadows, small details kept, sharpness and whether the output looks
  like the target world, against simply pasting a cut-out.
- **So far:** both beat pasting on object error (0.075 and 0.073 against 0.093). Not trained on photos yet.

### [World Transfer Model v0.2](world-transfer-model.v0.2): the architecture document, on photos

A bus in a street becomes a train on the railway: every entity of a photo is replaced by the one that serves the same
purpose in another world, and drawn in the place, light and pose of the old one. One small network is trained, by putting
photos it took apart back together, without labels.

- **Tracks:** whether a match serves the same purpose, the error of rebuilt entities, how well light and pose follow the
  place, and how often a picture looks like its target world, all against simply pasting a cut-out.
- **So far:** the purpose is right for 74% of the entities (looks alone 68%, chance 24%), also in worlds that were never
  trained on. New entities get the light of the place to within 5%, but pasting them with a computed light is still closer to
  the photo, and one picture in three looks like its target world.

### [SF-InstUNet v0.1](domain-generalizable-segmentation.v0.1): segmentation that generalises

A U-Net for instance segmentation built to learn shapes rather than colours, trained on one domain of drawn scenes and
tested on domains it never saw.

- **Tracks:** panoptic quality in the training domain and in four unseen ones, against a plain U-Net of the same size.
- **So far:** unseen-domain quality of 0.45 against 0.39, both with style augmentation, which does most of the work.

### [Semantic image morphing](semantic-image-morphing): a car becomes a dog

A small convolutional β-VAE learns to redraw cars and dogs, without labels or pairs. The morph is a walk between the two
latent codes.

- **Tracks:** how well the two ends are redrawn (PSNR, SSIM, sharpness), what a code costs in nats, and whether the
  middle pictures are more than a cross-fade.
- **So far:** smooth but blurry morphs, and the middles are still mostly a mix of their two ends.

### [Semantic image morphing v0.2](semantic-image-morphing.v0.2): the shape of A, the skin of B

Photo A keeps its shape, its place and its background, and its object takes the look of the object of photo B. Frozen
VGG16 features tell which patch of B plays the role of each patch of A. A small convolutional network (1.58 million
weights, the only trained part) repaints the copied patches with A's lines. It trains on photos of anything, without
labels.

- **Tracks:** how many of A's lines survive, how much of the way to B's colours and patterns is covered, and visible
  seams, on 13 kinds of objects kept out of the training and on familiar ones.
- **So far:** 76% of the lines and 70% of the colours in one pass of 0.7 seconds, the same for kinds it never saw.
  Finding the object without an outline works on 4 photos in 10.

## Around the experiments

| Path | What it holds |
|---|---|
| [`utils/`](utils) | `stwm_utils`, the code the three STWM versions share, and the dataset downloaders |
| [`tools/`](tools) | the script that checks the measurable rules of `AGENTS.md` |
| [`AGENTS.md`](AGENTS.md) | how research, code and tests are done here |

## Running one

Every experiment folder is its own [uv](https://docs.astral.sh/uv/) project, so run commands from inside it:

```bash
cd world-transfer-model
uv sync --extra dev
uv run pytest
```

Training and evaluation commands are in each folder's `docs/usage.md`. Runs are tracked with
[MLflow](https://mlflow.org). Datasets, checkpoints and runs are not committed.
