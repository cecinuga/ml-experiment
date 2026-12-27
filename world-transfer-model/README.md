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
B](#proposal-b-field-wtm) · [The last step](#the-last-step-for-both) · [The test](#the-test) · [Results](#results) ·
[What did not work](#what-did-not-work) · [Limits](#limits) · [How it was tested](#how-it-was-tested) ·
[References](#references)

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
Xeon at 2.1 GHz: 3,000 steps take about 35 minutes for Token WTM and 70 for Field WTM on one core each. At the size
planned for photos (untrained, 12 objects) A draws its cut-outs in 85 ms, once per object, and its shadows in 5 ms per
frame at 240 × 424. B's network takes 26 ms per frame on a 60 × 108 grid, without the encoder and decoder around it.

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
