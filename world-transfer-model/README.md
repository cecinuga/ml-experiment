# World transfer models: two small proposals, built and tested

**Take a street and a village. Every object of the street becomes the village's entity with the same purpose, a car
becomes a carriage, while position, size and light stay within thresholds chosen at inference. Two models do it here,
with fewer than a million weights at this scale. No transformer, no attention, no critic, no diffusion, no paired
pictures.**

![Six scenes, their true counterparts in another world, and three ways to make them](docs/images/transfers.png)

*Worlds that no network saw in training. The first six scenes of the test set, not picked by hand. "True counterpart" is
the same scene drawn with the other world's table: the right answer, used to score and never to train.*

The task comes from the [architecture draft](docs/architecture-draft.md). This page explains the two proposals, why they
are built this way, and what a test on drawn worlds says about them, including what went wrong. Nothing here has been
trained on photos yet. The commands are in the [usage guide](docs/usage.md).

**Contents:** [Three decisions](#three-decisions-before-any-network) · [Proposal A](#proposal-a-token-wtm) · [Proposal
B](#proposal-b-field-wtm) · [The last step](#the-last-step-for-both) · [Architecture](#architecture) ·
[Training](#training) · [The test](#the-test) · [Results](#results) · [What did not work](#what-did-not-work) ·
[Limits](#limits) · [How it was tested](#how-it-was-tested) · [References](#references)

## Three decisions before any network

**A threshold is solved, not learned.** The draft wants every invariant to have a threshold tunable at inference. A loss
`λ (v − v_in)²` can't give one: against a world that wants `v_world`, its best answer moves by
`(v_world − v_in) / (1 + λ)`. That is proportional to the pull, so it is different for every object, and λ is frozen
when training ends. The constrained problem has a closed form, the projection of `v_world` on a ball of radius τ around
the input's value:

```
v* = v_in + (v_world − v_in) · min(1, τ / |v_world − v_in|)
```

[`wtm/tolerance.py`](wtm/tolerance.py) does this for position, size and light before a network runs. The network gets a
plan that is already legal, and the losses only teach it to obey the plan.

**The world comes as entities, never as an average.** A regressor answers with the mean of everything that fits its
input. Told only "medieval", it draws the mean of all carriages, which is not a carriage. Told *this carriage*, almost
nothing is left to guess. So a world is a table of entities outside the model (cut-out, purpose, natural size, light),
each object retrieves the k with the nearest purpose, and k is an argument at inference.

**Purpose is a measured similarity.** [`scripts/purpose_matching.py`](scripts/purpose_matching.py) checks on public word
vectors that nearest-by-meaning finds the answers a person would accept, written down before the run: 45 queries into a
medieval and a forest bank, right at first place for 80% and in the top three for 89% (95% interval 78 to 96%). Car
finds carriage. In the forest, street lamp finds tree, then firefly. The first is a match of form and the second of
purpose, so in natural worlds a shortlist by purpose should be re-ranked by silhouette.

**No transformer and no attention, in any part.** Attention is a sum weighted by query-key similarities. Here the
similarity only *ranks* the entities of the bank, as the draft's cosine search asks, and the k nearest then count the
same. The networks are convolutions and small MLPs. Tests keep it that way: sharpening every similarity must not change
the output, and the package's source may not contain a softmax. The parts around the models have an attention-free
choice too: word vectors (a lookup table) for purposes and text prompts instead of a CLIP text encoder, which is a
transformer, and a convolutional segmenter as in [`world-swap.v0.1`](../world-swap.v0.1).

## Proposal A: Token WTM

The scene is a list of entities. Each one is redrawn, and the picture is assembled from the list.

```
matched cut-outs ─► codes ─► mixer ─► decoder ─► one cut-out per object ─► placed, lit, stacked far to near ─► + shadows
  (world bank)     shape 32          colours and     in the plan's box       with the plan's light
                   colour 24         transparency
```

The mixer is the transfer step: `z = z₁ + g(mean f(zᵢ, qᵢ − p), z₁, p)`, an MLP per match, a plain mean over the k
matches, and an MLP that starts at zero. Untrained, it copies the best match `z₁`.

Position, size and light are exact by construction. The decoder draws in a unit box and never learns where or how big
the object is. Shape, in Kendall's definition, is what is left after removing location, scale and rotation, and that is
the same line the draft draws between what changes and what stays. (A drawing may stop short of its box, so at inference
it is stretched until it fills it. That step has no weights either.)

It trains on real scenes of one world at a time: the layout goes in, the scene must come out, and the best match of each
object is a *damaged cut-out of that object*, to be repaired with the help of other entities of its kind.

## Proposal B: Field WTM

One convolutional pass reads the input picture and repaints all of it.

```
input picture, old silhouettes, old and new light ─────────────────────────────┐
matched cut-outs ─► codes ─► mixer ─► feature patches, placed at the plan's boxes ─► U-Net ─► gain, paint, mask
```

The output is `input · gain · (1 − mask) + paint · mask`: recolouring the ground or removing a shadow is a smooth gain,
and new paint should appear only where the network asks for it. (It asks for it nearly everywhere, see
[what did not work](#what-did-not-work).)

It needs pairs, and there are none, so it trains by back-translation. A real scene of world *b* is crudely pasted into
world *a* by the baseline ([`wtm/paste.py`](wtm/paste.py)), and the network must turn that flawed copy back into the
real scene. Flaws on the input side only hide information, and the network learns to undo them. On the target side it
would learn to make them. One flaw must not be there: the real scene's own shadows. They are the answer, so they are
erased from the copy, and rough random shadows are drawn under the pasted objects.

Nothing is structural here. Position, size, light and coherence are learned habits, and have to be measured. In exchange
shadows, contacts and borders come out of the same pass as the objects.

## The last step, for both

Neither network keeps what no segmenter reported, a stain on the road for example. So the last step puts it back without
weights: `output · input / local mean of the input`, everywhere except where an object is or was and around its feet,
where shadows go ([`keep_detail`](wtm/paste.py)). The network decides the colour of the new ground, the input what lies
on it. The local mean is 15 pixels wide, chosen on worlds that are not in the tables below.

## Architecture

| | A: Token WTM | B: Field WTM |
|---|---:|---:|
| learned weights | 367,077 | 848,777 |
| size on disk, 32-bit floats | 1.5 MB | 3.4 MB |
| multiply-adds per picture | 245 M | 587 M |
| time per picture, network alone | 17 ms | 32 ms |
| time per picture, with the plan and the last step | 28 ms | 43 ms |
| what a pixel depends on | the codes of its object; for shadows, 68 × 68 pixels around it | 70 × 70 pixels around it, and averages of the whole picture (GroupNorm) |

For one picture of 64 × 64 with four objects and a world of 30 entities, on one core at 2.8 GHz. The multiply-adds are
those of the layers with weights. 66 M of them encode the world. They are the same for every picture of that world, so
they could be done once (the code does not do that yet).

**Where the weights are.** Encoder and mixer ([`layers.py`](wtm/layers.py)) have the same shape in both models and are
trained separately. The rest is in [`token_model.py`](wtm/token_model.py) and [`field_model.py`](wtm/field_model.py).

| Part | From → to | Layers | A | B |
|---|---|---|---:|---:|
| `encoder.shape` | silhouette and grey relief of a cut-out → 32 numbers | 3 convolutions with stride 2 (24, 48, 64 channels), linear | 71,384 | 71,384 |
| `encoder.colour` | colours of a cut-out → 24 numbers | 3 convolutions with stride 2 (24, 32, 32), linear | 29,392 | 29,392 |
| `mixer` | codes of the k matches → code of the new entity | 2 MLPs, 128 hidden units | 58,936 | 58,936 |
| `decoder` | code → cut-out of 32 × 32 with transparency | linear, 3 × (double the size, convolution) (64, 48, 32), convolution | 185,620 | |
| `shadow` | where objects stand, and the light → shadows | at half size: convolution, 4 dilated ones (24 channels, dilation 1, 2, 4, 8), convolution | 21,745 | |
| `patches` | code → patch of 16 × 16 with 24 features | linear, 2 × (double the size, convolution) (48, 48), convolution | | 108,073 |
| `stuff` | codes of ground and sky → 24 features each | linear | | 1,368 |
| `unet` | 64 channels of 64 × 64 → gain, paint, mask, coverage | 3 levels (32, 64, 96 channels), 6 residual blocks | | 579,624 |
| **all** | | | **367,077** | **848,777** |

The convolutions are 3 × 3, except a few of 1 × 1 and 2 × 2 that only change the number of channels or the size. The
activation is GELU. Only the residual blocks of the U-Net normalise, with GroupNorm in 8 groups.

**What has no weights:** the search for the matches, the thresholds, placing, lighting and stacking the objects, the
last step, and the world itself. A new world is new data and never a new weight.

**Weights and work are different costs.** Weights do not grow with the picture. Work does, and not in the same way. A
spends 64% of its multiply-adds in the decoder, which draws a cut-out of 32 × 32 per object, however large the picture
is. Only its small shadow part, 22 M, runs on every pixel. B spends 84% in the U-Net, which runs on every pixel, however
many objects there are. So a larger picture costs B much more than A, and a crowd costs A more than B.

**Hyperparameters of the networks**

| | Value | What it decides |
|---|---|---|
| code of an entity | 32 for the shape, 24 for the colours | how much of a cut-out survives the bottleneck |
| purpose | a vector of 16 | the search key, given and not learned |
| cut-out | 32 × 32, colours without their light, and transparency | the finest detail that A can draw |
| `data.bank_per_purpose` | 5 | entities of each of the 6 purposes in a world; ground and sky are added |
| `data.k` | 4 | matches per object in training; any number works at inference |

**Chosen at inference, without training:** `k`; the thresholds on position, size and light, from 0 (keep the input's) to
infinity (take the world's); and the distance in purpose beyond which an object has no counterpart and stays as it is.

## Training

Neither model ever sees a pair, the same scene in two worlds. Both rebuild scenes of one world out of parts of that same
world. So far the scenes are drawn ones ([the test](#the-test)). One step ([`training.py`](wtm/training.py)):

1. **Draw** 32 new scenes, 4 in each of 8 worlds, and a new bank for each world. Nothing repeats, a run sees 96,000
   scenes.
2. **Hide the answer.** A gets the layout of the scene (boxes, light), with the purposes as another world would express
   them, and no picture. B gets a picture: the scene pasted into another world, without its true shadows.
3. **Give each object its matches.** The best one is a cut-out of the object itself, damaged like a real one: a third of
   them lost a side, the light was removed with an error of 8%, there is noise. The others are other entities of its
   kind.
4. **Rebuild** the scene, compare it with the original, and correct the weights.

Why this teaches a transfer: the only way to a low loss is to draw what the bank holds, where the plan says. The network
is never told which world that is. At inference the bank is the new world's, and the job is the same.

```
loss = picture + 0.5 · cover + 0.5 · rebuild (A only)
```

- `picture`: mean absolute error of the colours. A pixel where an object is or was counts 5 times.
- `cover`: the same error between the pixels that the output's objects cover and the masks of the original's objects. On
  photos those masks come from a segmenter.
- `rebuild`: a cut-out of the bank must survive encoder and decoder. It teaches the codes directly, whatever the scene.

| Setting ([`config.py`](wtm/config.py)) | Value | |
|---|---|---|
| `train.steps` | 3,000 | one batch each |
| `data.batch_worlds` | 8 | worlds per step |
| `data.scenes_per_world` | 4 | so a batch is 32 scenes |
| `data.worlds` | 100 | training worlds; 12 others validate, and 20 others are the test |
| `train.lr` | 0.002 | the peak, with AdamW; then a cosine down to 5% of it |
| `train.warmup` | 200 | steps of linear warm-up |
| `train.weight_decay` | 0.01 | AdamW's pull of the weights towards 0 |
| `train.grad_clip` | 1 | largest norm of the gradient |
| `train.object_weight` | 4 | extra weight of the pixels of objects |
| `train.w_cover` | 0.5 | weight of `cover` in the loss |
| `train.w_rebuild` | 0.5 | weight of `rebuild` |

What a run costs, and how it learns:

| | A: Token WTM | B: Field WTM |
|---|---:|---:|
| time for a run, one core at 2.1 GHz | 30 min | 67 min |
| peak memory | 1.1 GB | 1.4 GB |
| error on the validation worlds (`picture`) after 1,000, 2,000, 3,000 steps | 0.049, 0.040, 0.038 | 0.051, 0.042, 0.039 |

The mean of two seeds, which differ by less than 0.005 at 1,000 steps and by 0.001 at the end. The last row says how
each model learns, not which one is better: where an object *was* depends on the input, and theirs differ. The
[results](#results) compare them.

## The test

On photos nobody knows the right answer, so the worlds are drawn ([`wtm/worlds.py`](wtm/worlds.py)). A world is a table:
how each of six purposes is shaped, coloured and sized, the ground, the sky, the usual light. The same scene drawn with
another table is the true counterpart.

- Pictures of 64 × 64, up to four objects. 100 worlds to train on, 20 others never seen, 512 scenes each.
- Objects of a kind differ as much as real ones. Two drawn silhouettes of a kind overlap by 0.59, two COCO ones by 0.54
  ([`scripts/silhouettes.py`](scripts/silhouettes.py), 15,194 objects of 74 kinds). The first version had 0.81: far too
  easy, and any method looked good on it.
- Small dark marks lie on the ground and no segmenter reports them. A faithful transfer keeps them.
- Purposes, boxes and light are given, so matching and segmentation are *not* tested here.
- An independent judge network, which no model ever meets, measures positions and sizes on the pictures.

Baselines: the unchanged input, and *paste*, the same plan with the best cut-out pasted in and no learned weight.
Ablations: *other entities only* (`data.follow=0`, no cut-out of the target itself in training) and *one code per world*
(`model.whole_world`, every object gets the average of the bank, the world code of the semantic STWM v1.0). For Field
WTM: *leaked shadows* (`data.fake_shadows=false`) and *repaint everything* (`model.keep_input=false`).

## Results

Worlds never seen, thresholds at zero, 512 scenes, the mean of two seeds. The seeds differ by less than 0.001 in the
errors, 0.04 in the details and 0.02 in the last column.

| | error on objects | error elsewhere | new shadows | old shadows left | marks kept | sharpness | right world |
|---|---|---|---|---|---|---|---|
| *perfect score* | *0* | *0* | *1* | *0* | *1* | *1* | *1* |
| another true object of the kind | 0.067 | 0.000 | 1.00 | 0.01 | 1.00 | 0.99 | 0.70 |
| input, unchanged | 0.173 | 0.129 | | | | | 0.02 |
| paste, no learned weight | 0.093 | 0.024 | 0.88 | 0.85 | 0.94 | 0.98 | 0.57 |
| **A: Token WTM**, 367,077 weights | 0.075 | 0.018 | 0.95 | 0.15 | 0.66 | 0.84 | **0.64** |
| **B: Field WTM**, 848,777 weights | **0.073** | 0.018 | **1.00** | **0.10** | 0.68 | 0.83 | 0.57 |

Errors are mean absolute differences of colours in 0-1. The second row is the floor that matters: nobody can guess
*which* carriage the true picture shows, so even a real picture with another carriage scores 0.067. *Right world* is the
share of lone objects that look more like the target world than like the 19 others.

- **Both beat pasting** on the objects, and by far on shadows: pasting leaves 85% of the old shadows and adds none.
  They are softer than the truth, and B's objects are recognised as their world no more often than pasted ones.
- **New worlds work without training.** On the 100 training worlds the errors are no better (0.079 and 0.078 on the
  objects, where the floor is 0.072). That comes from the bank: *one code per world* recognises 33% of the objects as
  their world on new worlds, where per-object matches trained the same way reach 54%.

**The thresholds.** The judge reads positions and sizes off the pictures. "Obedient" is what the same ruler reads on
true pictures that respect the threshold, its own error included.

| allowed change of size (log) | obedient | A | B | paste |
|---|---|---|---|---|
| 0 | 0.048 | 0.050 | 0.080 | 0.099 |
| 0.10 | 0.093 | 0.094 | 0.101 | 0.116 |
| 0.20 | 0.154 | 0.153 | 0.156 | 0.164 |
| 0.50 | 0.188 | 0.187 | 0.195 | 0.203 |

Median over about 700 objects. Past 0.3 nothing moves any more, because the target worlds do not ask for more. Object by
object, A is off the plan by 0.034 where the ruler alone gives 0.032, B by 0.062. Position tells the same story: 0.038
and 0.046 of an object's size, where the ruler gives 0.034. So A obeys as well as can be measured, and B nearly.

Light is the weak one: with no change allowed, the light read off the ground is still 0.076 off in A and 0.073 in B. In
A most of that comes from outside the network. With the exact light in place of the 3% estimate and the exact ground
colours in place of the bank's damaged ones, 0.033 remains.

![The same scenes with four thresholds on size](docs/images/size-threshold.png)

*Token WTM with four thresholds on size, one network, nothing retrained.*

**Shape and colour are separate switches in A.** With the shape code of one entity and the colour code of another, the
drawing overlaps the first one's silhouette by 0.94 (the two entities: 0.52) and is 0.04 from the second one's colours
(0.23 from the first one's). No loss asked for it: the shape code is made from silhouettes only
([`scripts/shape_or_colour.py`](scripts/shape_or_colour.py)).

**Which one first?** A. The two draw equally well, and A has the thresholds by construction, fewer than half the
weights, and objects that can be inspected, cached and moved. B should pay off where scenes are messy (contacts,
occlusions, shadows that follow no simple rule), which these drawings are too clean to show.

## What did not work

- **Field WTM ignores the picture, and the first cure failed.** The first version painted every pixel from the plan,
  scored well, and kept 5% of the contrast of the marks on the ground, the one thing it was meant to do better. So the
  output became the input times a gain, with paint only under a mask, and the answer's shadows were taken out of the
  training inputs. Prediction: at least 70% of the marks. Result: 6%. The gain branch does hold the marks, but paint is
  free and the marks are 1% of the loss, so the mask ended up at 0.73 to 0.96 everywhere, bare ground included. A form
  that *can* keep is not a reason to keep. What helped is the last step, which has no weights: 68%, and 66% in A, which
  never sees the picture at all. The missing third lies around the feet, where a mark could be a shadow.
- **Both changes were nearly useless.** Without the clean shadows 13% of the old shadows are left instead of 10%, with
  seeds 0.02 to 0.04 apart. The prediction was more than 50%.
- **The picture error rewards blur.** Training on other entities only gives Token WTM the *lower* error (0.068 against
  0.075) and the worse picture: 60% of the true edge strength instead of 84%, and 54% of the objects recognised as their
  world instead of 64%. The average of all carriages is close to every carriage. Sharpness and `right_world` are there
  to catch it.
- **A softmax over the matches.** The first networks weighed the k matches by similarity. That is attention without
  learned projections, so it was replaced by a plain mean and every network was retrained. Nothing was lost by it.
- **"What is it for" as the search key.** ConceptNet's *used for* phrases were expected to beat the object's plain name.
  They found the accepted answer first in 58% of the queries, the name in 80%.
- **A picture as a prompt, by names only.** With the telling object visible (a surfboard, a cow) the names in a COCO
  picture find the right world out of eight 96% of the time. With it hidden, 54%.

## Limits

- The real photos are ready but not used yet: 6,726 of them in eight worlds, two of which are only in the test folder
  ([the photo dataset](docs/dataset.md)). Everything below is about the drawn worlds.
- Everything here is drawn: 64 × 64 pictures, flat colours, up to four objects, one light. It shows that the pieces work
  together and that the thresholds hold. It says nothing about texture, perspective or real segmentation errors.
- Boxes, purposes and light are given with small errors. On photos they come from a segmenter and a light estimate, and
  their errors go straight into the output.
- Matching is easy in the drawn worlds. The word test has 45 queries and answers written by one author.
- The drawn shadows follow one simple rule. Real ones do not.
- Still images only. For video, the plan should be made once per tracked object and smoothed, never per frame.
- The marks are dark spots that multiply the ground's colour, the case `keep_detail` is made for. Details that are not
  of that kind (a coloured line, a puddle) are not tested.
- The two attention-free prompts were tested on words and labels, not with an image encoder.

## How it was tested

`uv run pytest` checks, on synthetic data: the thresholds are never exceeded and are exact at their limits; the draws
are reproducible; similarities rank the matches and never weigh them; no softmax in the package; Token WTM does not see
the input picture; Field WTM can return its input; an object without an analogue keeps its pixels; the last step brings
back marks and never touches objects or shadows; the training inputs do not hold the answer's shadows; every weight gets
a gradient; both models can learn one batch; and a smoke run of each network reaches MLflow and its checkpoint loads.

The predictions were written before the runs, and the ones that failed are above. Everything ran on 4 cores of an Intel
Xeon at 2.1 GHz. At the size planned for photos (untrained, 12 objects) A draws its cut-outs in 85 ms, once per object,
and its shadows in 5 ms per frame at 240 × 424. B's network takes 26 ms per frame on a 60 × 108 grid, without the
encoder and decoder around it.

## References

- Deep Sets, [arXiv:1703.06114](https://arxiv.org/abs/1703.06114): the mixer's form.
- Retrieval instead of weights: semi-parametric synthesis, [arXiv:2204.11824](https://arxiv.org/abs/2204.11824), and
  instance-conditioned GAN, [arXiv:2109.05070](https://arxiv.org/abs/2109.05070).
- Scenes as sprites: DTI-Sprites, [arXiv:2104.14575](https://arxiv.org/abs/2104.14575).
- Synthetic input, real target: back-translation, [arXiv:1511.06709](https://arxiv.org/abs/1511.06709), and ObjectDrop,
  [arXiv:2403.18818](https://arxiv.org/abs/2403.18818).
- Knobs and constraints: YOTO (Dosovitskiy and Djolonga, ICLR 2020), GECO,
  [arXiv:1810.00597](https://arxiv.org/abs/1810.00597), and CCPO, [arXiv:2310.03718](https://arxiv.org/abs/2310.03718).
- Data of the two checks: [ConceptNet and Numberbatch](https://github.com/commonsense/conceptnet-numberbatch)
  (CC BY-SA 4.0) and the COCO val2017 annotations (CC BY 4.0). Neither is copied into this repository.
- Our own, as far as we know: solving the thresholds in closed form in front of a one-pass generator, and training each
  object on a damaged cut-out of itself among other entities of its kind. Tested only on drawn worlds.
