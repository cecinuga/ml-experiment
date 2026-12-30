# World Transfer Model v0.2: the same scene, in another world

**A bus drives through a street. Send the street to the railway world and a train should come out: not because buses look
like trains, but because both are there to move people along the ground. This experiment builds the
[World Transfer Model](docs/architecture.md) (WTM) as its document describes it and tests its claims, one by one, on real
photos. One network of 462 thousand weights is trained. No transformer, no attention, no diffusion, no labels, no paired
pictures.**

![Photos, the same scenes in two other worlds, and the same entities pasted without a network](docs/images/transfers.jpg)

*Validation photos, sent to two other worlds each. "Pasted" is the same choice of entities without the network. The first
three rows were picked because they show the idea: a bus becomes a train, sheep become elephants, a train becomes a bus.
The giraffe and the last row show what also happens: where a world has nothing with the same purpose, or the match is wrong,
a freight train becomes a suitcase. [Photo credits](docs/images/CREDITS.md).*

This is a toy on purpose. It has to say whether the architecture works before anyone pays for a big training. Medium and
big configurations are ready ([three sizes](#three-sizes)). The commands are in the [usage guide](docs/usage.md).

**Contents:** [The idea](#the-idea) · [What is learned and what is not](#what-is-learned-and-what-is-not) ·
[The InvariantEncoder](#the-invariantencoder-four-measurements-and-a-purpose) ·
[The world store](#the-world-store-and-choosing-together) · [The WTM](#the-wtm-itself) · [Architecture](#architecture) ·
[Training](#training) · [Results](#results) · [What went wrong first](#what-went-wrong-first) · [Limits](#limits) ·
[Three sizes](#three-sizes) · [How it was tested](#how-it-was-tested) · [Licences](#licences) · [References](#references)

## The idea

A picture mixes two kinds of facts. *What is there*: colours and shapes. *How it is there*: where, how large, in what
light, in which pose, and what for. To move a scene to another world, change the first kind and keep the second.

So the document describes every entity twice, with two encoders. `z^t`, colours and shape, does not depend on the scene.
`z^i`, position, size, purpose, light and pose, depends on nothing else. The WTM is a function of both that draws the
entity:

```
training     z^t of a car         + z^i of the same car   ─► WTM ─► must be that car again
inference    z^t of a carriage    + z^i of the car        ─► WTM ─► the carriage, where the car was, in its light
```

This is why no labels and no pairs are needed. In training the right answer is the photo itself. And the network can't
cheat by copying, because it never sees the input entity: `z^t` is taken only from entities of the reference world, and
what it is asked for, the light and the pose, was removed from it first.

## What is learned and what is not

The document asks that invariants are "guaranteed by the architecture where possible". Taken seriously, that leaves
surprisingly little for a network to learn:

| Part of the document | Here | Weights |
|---|---|---:|
| Entities | read from COCO's and LVIS's outlines, with a threshold for the smallest one | 0 |
| InvariantEncoder: position, size, light, pose | measured in closed form | 0 |
| InvariantEncoder: purpose | a frozen MobileNetV2 looks at every entity; the rest is linear algebra, solved once | 2.2 M, frozen |
| TransformEncoder | the encoder of TAEF1, a tiny convolutional autoencoder | 1.2 M, frozen |
| World store, top-k, joint selection, prompts | nearest neighbours, counting, beam search | 0 |
| **World Transfer Model** | **a small convolutional network** | **462 k, trained** |
| Recomposition | entities stacked far to near, after decoding | 0 |
| Decoder | the decoder of TAEF1 | 1.2 M, frozen |

## The InvariantEncoder: four measurements and a purpose

**Position and size** are a frame, four numbers per entity. The network never sees the frame as something to produce: the
reference is laid into it by geometry. An object gets the *area* of the one it replaces, keeps its own proportions and
stands on the same spot, because a wide bus squeezed into the outline of a tall lamp is neither. A region (road, sky,
grass) takes the outline of the region it replaces.

**Light** ([`light.py`](wtm/light.py)) follows the simplest model of a picture, colour of the thing times light:

```
I(q) = A(q) · exp(l + s · q)          q = place on the entity, -1 to 1
```

`l`, three numbers, is the colour and strength of the scene's light, read off the whole picture with shades-of-grey. `s`,
two numbers, is which side of the entity is brighter: the slope of a plane fitted to the logarithm of its brightness. In
the logarithm the paint is a constant and drops out, so a red car and a white car under one sun give the same `s`. Divide
the light out and `A` is left, the colours the document calls absolute. That is all the TransformEncoder gets to see.

**Pose** ([`pose.py`](wtm/pose.py)) must mean the same for a car and for a tree, so it can't be the outline. Two numbers
survive a change of shape. The *tilt* is the angle of the long axis modulo 90°: a car on flat ground and an upright tree
both have 0, a car on a ramp and a leaning tree both have 10. The *facing* is which side is heavier. Both are smooth
functions of the mask, so a loss can read them. A turn out of the picture's plane (a car seen from the front or from the
side) leaves no trace in either, and that part of the pose is not handled.

**Purpose** ([`purpose.py`](wtm/purpose.py)) is the hard one. The document's question is *"what are you for, here?"*, and
the *here* means that looks can't be the whole answer. A purpose is a vector with three parts:

1. What the entity looks like to a pretrained network.
2. What its surroundings say about it. Take the looks `x` of an entity and a description `y` of what is around it.
   Canonical correlation analysis finds the directions of `x` and `y` that agree most over all photos. Those directions
   are exactly "the part of a thing that its scene explains". Linguists have the same idea about words: you know a word by
   the company it keeps. It is an eigenvalue problem, solved in a second. The same car gets another vector on a road than
   in a museum.
3. How high in the picture it is. That a sky is above everything is most of what a sky is for.

Two entities have the same purpose if the cosine of their vectors is high. Nobody ever tells the model what a car is.

## The world store, and choosing together

A world is a file, not weights ([`store.py`](wtm/store.py)). For each of up to 400 entities it holds the key (purpose) and
the value (colours and shape, without light). For the world as a whole it holds which kinds of entities appear together
in photos, what its pictures look like on average, and which words its captions use. A new world is a new file, with the
same network.

**Choosing the world.** A picture prompt is compared with the average look of each world, a text prompt with the words of
its captions, both by cosine similarity. A rare word such as "zebra" counts more than "the".

**Choosing the entities.** The document's counterexample: a car next to a fuel pump, sent to a medieval village. Matched
one by one, the car may become a litter carried by hand and the pump a trough of hay. Each match is fine, but litters
don't eat hay. So the top `k` candidates of all entities are chosen together:

```
max   Σ sim(entity, candidate)  +  β · 2/(n−1) · Σ compat(candidate, candidate')
       every entity                          every pair
```

`compat` says how much more often two kinds appear in one photo than chance would put them there (normalised pointwise
mutual information, −1 to 1). The document's sum over pairs grows with `n²` while the sum of similarities grows with
`n`, so the same β would mean something else in a crowded scene. The factor `2/(n−1)` repairs that. All `k^n`
combinations are too many to try, and a beam search looks at the best 32 partial ones. This example is a
[test](tests/test_matching.py), with exactly this outcome.

## The WTM itself

The network ([`nets.py`](wtm/nets.py)) draws one entity at a time, *divide et impera*:

```
reference, light removed ─► laid into the frame of the input entity, mirrored and turned into its pose
                              │
                              ▼
                     TransformEncoder (frozen) ─► z^t ───────────────┬───────────────► + ─► latent of the new entity
                                                                     ▼                 ▲
          its mask, where each cell lies, the light that falls on it ─► WTM ─► a change ┘ and a mask
          light and pose of the place, pose of the reference ───────► steer every block
```

It answers with a *change* of `z^t`, and starts with no change at all. Untrained, it is the pasted cut-out without light.
What it has to learn is to light it. It may correct the outline too, and hardly does. Blocks are ConvNeXt blocks with
3 × 3 convolutions, and half of them work at half the resolution. Light and pose of the place scale and shift the features
before each block.

The TransformEncoder reads the reference *after* it was laid in place. The document stores `z^t`, and so did the first
version of this code, but [a latent can't be resized](#what-went-wrong-first). So the store keeps the colours and the shape
as pixels, and they are encoded once their final size is known.

At the end every entity is decoded and they are stacked: regions side by side, then objects from far to near. The
document stacks them *before* decoding. That works too, and is an option, but it
[blurs every outline](#what-went-wrong-first).

## Architecture

| Part | From → to | Layers | Weights |
|---|---|---|---:|
| `inlet` | 22 numbers per cell (z^t 16, mask 1, light 3, place 2) → 96 channels | convolution 1 × 1 | 2,208 |
| `blocks` | 96 channels → 96 channels | 8 ConvNeXt blocks: depthwise 3 × 3, LayerNorm, 96 → 192 → 96. The 4 in the middle at half the resolution | 307,200 |
| `steer` | 13 numbers per entity (light 5, two poses 6, size 2) → a factor and a shift per channel and block | MLP 13 → 96 → 1,536 | 150,336 |
| `outlet` | 96 channels → change of z^t 16, change of the mask 1 | LayerNorm, convolution 1 × 1 | 1,841 |
| **World Transfer Model**, trained | | | **461,585** |
| TransformEncoder, TAEF1, frozen | 8 × 8 pixels → 16 numbers | 3 × 3 convolutions, 64 channels | 1,229,456 |
| Decoder, TAEF1, frozen | 16 numbers → 8 × 8 pixels | 3 × 3 convolutions, 64 channels | 1,229,443 |
| MobileNetV2 without its last layer, frozen | an entity of 128 × 128 pixels → 1,280 numbers | inverted residual blocks | 2,223,872 |

| | |
|---|---:|
| size on disk of the trained part, 32-bit floats | 1.8 MB |
| multiply-adds of the WTM for an entity in a window of 128 × 128 pixels | 49 M |
| the same for the TransformEncoder and the Decoder | 3,824 M and 4,419 M |
| time from the entities of a photo to the picture, 4 CPU cores | 0.22 s |
| memory of an inference | 1.4 GB |

A window has 8 × 8 to 32 × 32 cells of 8 pixels, the smallest one that holds the entity. So the WTM is about 1% of the
work of a transfer, and the frozen networks around it are nearly all of it.

## Training

One step ([`training.py`](wtm/training.py)), from memory:

1. **Pick** 32 entities of real photos, 70% objects and 30% regions.
2. **Take each one apart.** Its light is divided out. An object is also turned by up to 12°, mirrored, and in half of the
   cases loses a piece: a side is cut off or a hole is punched, as when something stood in front of it. What remains is laid
   into its old place and encoded: that is `z^t`. Light and pose of the original are measured: that is `z^i`.
3. **Put it back.** The WTM draws it from the two. A piece of 64 × 64 pixels is decoded and its colours are compared with
   the photo's, and so is the outline.
4. **Swap.** The same 32 entities change places, objects with objects and regions with regions, as at inference. There is
   no right picture now, but there are three questions with a right answer. Is the light on the new entity the light of the
   place? Does it stand like the one it replaces? And does it still have its own outline?
5. **Correct** the weights of the WTM. Nothing else is trained.

```
loss = colour + 0.2 · shape + 0.2 · keep  +  0.1 · light  +  0.1 · pose
       └──────────── L_rec ────────────┘     └─ λ_l ───┘     └─ λ_p ──┘
```

- `colour`: mean absolute error of the pixels, after the frozen decoder.
- `shape`: mean absolute error of the mask, per cell of the entity.
- `keep`: the same in step 4, where the outline must stay that of the reference. It is not in the document, and
  [the pose loss needs it](#what-went-wrong-first).
- `light`: distance in logarithms between the light found on a decoded piece of the new entity (mean colour, and which side
  is brighter) and the light it should have in closed form.
- `pose`: how far the axes are apart, and whether the wrong side is the heavier one.

The frozen encoder is most of the work of a step on a CPU, and its answers don't depend on what is being trained. So the
first 150 batches are kept and the later steps use them again, with a new piece decoded every time. A step then takes
0.57 s instead of 1.31 s on 4 CPU cores. On a GPU this is switched off and every batch is new.

| Setting ([`config.py`](wtm/config.py)) | Toy | |
|---|---:|---|
| `transfer.steps` | 1,000 | one batch each |
| `transfer.batch` | 32 | entities, each drawn twice |
| `transfer.pool` | 150 | batches that are kept |
| `transfer.lr` | 0.002 | the peak, with AdamW; then a cosine down to 5% of it |
| `transfer.warmup` | 100 | steps of linear warm-up |
| `transfer.weight_decay` | 0.01 | AdamW's pull of the weights towards 0 |
| `transfer.grad_clip` | 1 | largest norm of the gradient |
| `transfer.region_share` | 0.3 | share of regions in a batch |
| `transfer.damage`, `transfer.turn` | 0.5, 12° | what is done to an object before it has to be put back |
| `transfer.w_shape`, `w_keep`, `w_light`, `w_pose` | 0.2, 0.2, 0.1, 0.1 | the weights in the loss |

## Results

All numbers are from the 759 test photos. The networks are the toy, trained with two seeds each; where a cell has one number,
both seeds gave it. Pictures are judged on 36 scenes, each sent to five other worlds.

| What the document says | Did it hold? |
|---|---|
| Purpose finds the counterpart in another world, without labels | **Yes.** 74% right, against 68% by looks alone and 24% by chance |
| Worlds are data: a new one needs no training | **Yes.** In two worlds never trained on, 62% and 66% right, and the light is as exact as in the others |
| A prompt finds its world | **Yes.** 94% with a picture, 90% with a sentence |
| Entities must be chosen together | **A little.** The choices fit together better, by a fifth of the way to real photos |
| An entity can be taken apart and drawn again | **Yes.** The network lights it as exactly as the closed form does. Pasting is still sharper, because the decoder loses detail |
| The lighting loss makes the light of the place count | **Yes, a little.** Rebuilding already teaches most of it; the loss brings the light 13% closer |
| The pose loss makes the pose of the place count | **No.** Geometry does that. The loss adds nothing, or it is cheated |
| The result looks like the other world | **One time in three.** The network is not to blame: pasting gives the same |

### Finding the counterpart

For each entity, does the best match in another world do the same job? The jobs are twelve groups of COCO's names (vehicle,
animal, ground, sky ...), written down before the first run and used only here.

| Best match by | All | Objects | Regions | Harbour, never seen | Snow, never seen |
|---|---:|---:|---:|---:|---:|
| **purpose** | **0.739** | **0.796** | **0.689** | **0.622** | **0.655** |
| looks alone | 0.684 | 0.782 | 0.598 | 0.595 | 0.607 |
| a random pick | 0.240 | 0.257 | 0.225 | 0.189 | 0.263 |

Purpose beats looks by 5.5 points (95% interval 4.9 to 6.1, drawing whole scenes again). Most of that is regions: out of its
context a sky is a blue surface, and so is a sea. On validation photos the surroundings alone add 3.4 points to the looks,
the height in the picture alone 4.3, and both 5.9.

A picture prompt finds its world in 94% of the cases and a caption in 90% (chance: 17%). With the telling words taken out of
the captions ("street", "train", "ocean") it is still 64%.

### Choosing together

| Weight β of the relations | Things that belong together, −1 to 1 | Similarity of the matches |
|---|---:|---:|
| 0, each on its own | −0.049 | 0.578 |
| **0.2, the default** | **−0.027** | **0.571** |
| 0.8 | −0.031 | 0.560 |
| *real photos of that world* | *0.047* | |

The joint selection does what the document wants, and costs 1% of similarity. It goes a fifth of the way to real photos, and
more β does not go further: the relations are counted between 16 kinds of things, and a kind is coarse. The search itself is
not the limit. With a beam of 32 it finds the best of all combinations in 99.5% of the scenes; choosing greedily finds it in
69%.

### Drawing an entity again

Every scene is taken apart and put together again. Mean absolute error of the colours, 0 to 1:

| | Whole objects | Objects with a piece missing | Regions |
|---|---:|---:|---:|
| the photo itself, through the autoencoder | 0.031 | 0.031 | 0.028 |
| pasted: reference × light, no network | 0.043 | 0.071 | 0.030 |
| pasted, then through the autoencoder: the best a network could do | 0.052 | 0.079 | 0.035 |
| **the WTM** | **0.051** | **0.079** | **0.037 and 0.036** |
| the WTM, put together as latents | 0.070 | 0.094 | 0.045 and 0.044 |
| the WTM before its training | 0.086 | 0.113 | 0.092 |
| the WTM, trained without geometry's mirroring and turning | 0.110 | 0.129 and 0.128 | 0.047 |
| pasted without mirroring and turning | 0.108 | 0.126 | 0.039 |

Before the training the network draws things without any light. Training takes 40% of the error away, and what is left is
not the network's. Pasting the reference, with the light multiplied on in closed form, is closer to the photo, but only
because it skips the autoencoder. Send the pasted picture through the autoencoder too and its error is that of the network.
So the network found the formula of the light, from pixels alone, and rebuilding has nothing more to teach it. The
document's recomposition in the latent space costs another 37% on objects.

### Obeying the place

| | Light: strength and colour | Light: which side | Pose | Outline changed, share of the object | Looks like its world |
|---|---:|---:|---:|---:|---:|
| before the training | 0.245 | 0.413 | 0.100 | 0% | 34% |
| **complete** | **0.049 and 0.047** | **0.045 and 0.047** | **0.100** | **0%** | **33% and 32%** |
| without the lighting loss | 0.059 and 0.060 | 0.048 and 0.050 | 0.100 | 0% | 34% and 33% |
| without the pose loss | 0.048 and 0.047 | 0.045 and 0.047 | 0.100 | 0% | 33% |
| without mirroring and turning | 0.059 and 0.050 | 0.046 | 0.216 | 0% | 35% |
| free to change outlines (no `keep`) | 0.108 and 0.095 | 0.117 and 0.107 | 0.065 | 31% and 28% | 32% and 31% |

Light is the distance to the light of the place, in natural logarithms: 0.05 is about 5% too bright or too dark. Pose is 0
when the new object leans and faces like the old one; the references as they were found have 0.220.

**Light.** Training brings its strength from 25% off to 5% off. Most of that comes from rebuilding alone, because an entity
can only be rebuilt in its own light. The lighting loss brings it another 13% closer, in both seeds. It had to be repaired
first: [its first version made the light worse](#what-went-wrong-first).

**Pose.** Mirroring and turning the reference before the network sees it halves the error, from 0.220 to 0.100. After that the
pose loss teaches nothing: without it the number is the same to three decimals. Without the geometry it teaches next to
nothing either (0.216). Only a network that may change outlines gets a better number, 0.065, and it gets it by
[cheating](#what-went-wrong-first).

**The world.** A frozen network that knows nothing of this model looks at each result and says which world's photos it
resembles most. One in three resembles the world it was sent to (chance: one in six; the input photo: 2%). The same entities
pasted do no better, so this is decided by the *choice* of entities. A look at the sheets agrees. A road that becomes a
dirt track keeps its vanishing point, the skyline keeps its outline, and those say "city" louder than the new surfaces say
"savanna". Beaches and forests, where surface is everything, arrive most often; railways, which live from the line of the
rails, never did in the validation pictures.

### The predictions

Written down before the final trainings, with what would refute them:

| Prediction | Outcome |
|---|---|
| On damaged objects the network is at least 10% closer to the photo than pasting, on whole ones at most 10% worse | **Wrong.** 11% and 19% worse. Not the network's fault: the autoencoder's |
| Without the lighting loss the light is at least 25% further off | **Wrong.** 15%; with the loss's first version even the other way round |
| Without the pose loss the pose is at least 10% further off | **Wrong.** The same to three decimals |
| Relations raise "belong together" for less than 2% of similarity | Right, by a small step |
| At least 70% of the pictures look more like the target world than like any other | **Wrong.** A third |
| Purpose beats looks by at least 2 points, and luck by twice in worlds never trained on | Right: 5.5 points, 3.3 and 2.5 times |
| Stacking latents costs at least 50% more error than stacking pixels | Right in direction, wrong in size: 37% |

### What this says about a bigger training

The architecture holds where the document is most original: purposes without labels, worlds as data, one place for what
changes and another for what stays. The network learns what it is asked. But in this toy nearly everything it is asked for
has a formula: position, size and pose are geometry, light is a multiplication. 462 thousand weights reach that formula in
11 minutes, so **more weights and more steps on the same task have little left to win**. The exception is a missing piece
of an outline, which has no formula and [was not learned](#what-went-wrong-first). More photos in the worlds help little:
with five times as many, 74.4% of the matches are right instead of 73.3% (validation photos).

What promises more is a task without a formula, on the same photos. Let the network also redraw the ground around an
object, and compare that with the photo: a shadow under a car, grass over a hoof and light bouncing off a wall are in every
photo, need no labels, and no cut-out has them. Two other parts hold the pictures back before the size of the network
does: the autoencoder, and the skyline of the old scene that every new region has to fill.

## What went wrong first

The first version of this code followed the document to the letter and failed in instructive ways. In order:

**The loss looked at the wrong thing.** The document says that transformations happen in the latent space, so the first
loss compared latents. After 1,500 steps every entity had the right colour, place and light, and looked like fog: an
error of 0.100 on objects, where simply pasting the cut-out has 0.043. The reason is this table, made of 12 validation
photos:

| What was done to the picture or its latent | Error of the latent | Error of the pixels |
|---|---:|---:|
| shrunk to half its size and enlarged again, then encoded | 0.442 | 0.036 |
| shifted by one pixel, then encoded | 0.256 | 0.039 |
| latent blurred over 3 × 3 cells | 0.302 | **0.085** |
| latent times 0.8 | 0.113 | 0.024 |

A latent changes a lot when nothing visible happens, and a blurred latent, which looks terrible, is *closer* than a sharp
one that is slightly off. A network that minimises such an error learns to blur. Now the result goes through the frozen
decoder first, and pixels are compared.

**Small encoders can't learn what a big one knows.** That version had its own TransformEncoder with 59 thousand weights,
trained from zero. It had to discover how an autoencoder writes textures down, in minutes. Using the frozen encoder makes
the model smaller and the result sharp from the first step.

**A latent can't be resized.** The document stores `z^t` and rescales the entity afterwards. Halving a latent and decoding
it gives 20.0 dB, where halving the picture itself gives 27.6 dB. So the store keeps colours and shape as pixels, and
encodes them once their size is known.

**Purpose could not be trained here.** A network that had to guess an entity from its surroundings and back (VICReg, no
labels) learned the training photos by heart: agreement 0.33 there, 0.15 on others. Its matches were right 43% of the
time, against 66% for the plain looks. The closed form of the same idea, CCA, adds to the looks instead.

**Holes stay open.** Half of the objects lose a piece before they have to be put back, in the hope that the network learns
to complete an outline. On photos it has not seen, it does not: inside the missing pieces the error of the outline is
0.050 of an object's area before the training and 0.050 after it. "Nothing there" is the safer guess, and a mean absolute
error rewards the safe guess. Cross-entropy, which rewards honest doubt, closed a fifth of the holes after 1,400 steps and
made the other edges worse. Showing the network the outline at 2 pixels instead of 8 made edges better and closed
nothing. (One seed each.)

**The network cheated on the pose loss.** Geometry mirrors a reference and turns it by up to 12°, and the document's pose loss
asks for the rest. A small convolutional network can't turn a thing around. It found something cheaper: it painted a pale
rectangle beside the object. With enough haze on one side an outline *measures* as leaning the right way. All curves looked
good, and the pictures were worse: on the test photos the pose error falls by a third, for 30% of the object's area in
haze. So the loss now also holds the outline while an entity is in another one's place (`keep`). That ended the cheat. It
also ended every gain in pose, and the light on new objects is twice as exact as without it, because the network has one
thing less to fake.

**The lighting loss had a bad ruler.** To save a decoding it read the light off the latent, with a linear map fitted to
photos. The network learned to please the map. By the map's reading the light on new objects was off by 0.06, in the
decoded picture by 0.10, and a network trained *without* the lighting loss had 0.09. Nothing but that comparison showed it,
and it came after the test photos had been read. So the loss now reads decoded pixels, every network was trained again,
and the test photos were read a second time. The results above are the second reading.

**A loss found poses that no outline has.** The correction of a mask can leave it at −0.01 where there is nothing. A pose
divides by the area of the mask, so where negative cells cancel positive ones it can become anything: the pose loss jumped
from 0.1 to over 600. A mask is now clamped before its pose is read, and a [test](tests/test_networks.py) keeps it so.

**Recomposition in the latent space blurs outlines.** An outline runs through the middle of a cell, and half a car plus
half a road is not the latent of a car's edge. On the test photos the error on objects is 0.070 that way, and 0.051 when
each entity is decoded and the pixels are stacked. Decoding every entity takes 0.22 s for a photo instead of 0.14 s. The
document's way is one option away.

## Limits

- **Entities come from annotated outlines.** No segmenter is part of this test. Photos of your own need a map of their
  entities, for example from a convolutional segmenter such as the one in [`world-swap.v0.1`](../world-swap.v0.1).
- **Worlds are what COCO has**: city, beach, farm, forest, savanna, railway, and harbour and snow for the test. There is no
  medieval village, so the document's carriage is not in it.
- **A pose is a tilt and a side.** A car seen from the front may replace one seen from the side. That is the most visible
  mistake in the pictures, next to wrong matches.
- **Nothing is invented.** If something hid a part of a reference, that part stays missing. New shadows on the ground are not
  drawn either.
- **Light has one colour, one strength and one slope.** Lamps in the dark, reflections and hard shadows stay in the
  "colours" of an entity.
- **The two weights of a purpose** (surroundings 0.5, height 0.5) were chosen on validation photos with the names of
  things as the judge. Nothing else has seen a name. The choice is not delicate: from 0.3 to 0.8 all give 74 to 76% there.
- **The GPU path was never run**, and medium and big were only timed, not trained to the end.
- Still images only. In a video, matches should be chosen once per tracked entity, not once per frame.

## Three sizes

| | Toy | Medium | Big |
|---|---:|---:|---:|
| photos to train on | 1,154 | about 5,400 | about 12,000 |
| scene, cut-out | 256, 128 px | 256, 128 px | 384, 128 px |
| trained weights | 461,585 | 1,573,777 | 6,379,537 |
| channels × blocks | 96 × 8 | 160 × 10 | 256 × 16 |
| steps × entities in a step | 1,000 × 32 | 10,000 × 64 | 60,000 × 48 |
| memory while training | 2.9 GB | about 8 GB | about 11 GB |
| on 4 CPU cores | 11 minutes | about 4 hours | about 4 days: it wants a GPU |

The dataset script knows the same three names. All results above are the toy's. Medium and big were trained for a few steps
only, to see that they run and to measure what they need; the times are those steps, multiplied.

## How it was tested

- **Predictions first.** What each claim should give was written down before the final trainings, with the number that would
  refute it. They stand in the results above, the wrong ones too.
- **Every choice was made on the validation photos.** The test photos were read twice: the first reading uncovered the
  [bad ruler](#what-went-wrong-first) of the lighting loss, the second one is reported here.
- **Two seeds** for everything that is trained, and a baseline for every claim: the pasted cut-out, the untrained network,
  looks without a purpose, a random pick.
- **Names judge, they don't teach.** The names of COCO's things decide if a match has the same job. No network and no choice
  at inference reads them.
- **89 automatic tests** on small drawn scenes with known answers: light that is taken off and put back leaves the colours,
  a mirrored outline has the mirrored pose, the joint selection finds the document's fuel pump, no layer is an attention,
  every trained weight gets a gradient, a changed input photo changes nothing but position, size, light and pose, and the
  scripts run from start to end.

## Licences

| What | Licence |
|---|---|
| TAEF1, encoder and decoder ([madebyollin/taesd](https://github.com/madebyollin/taesd)) | MIT |
| MobileNetV2 weights (torchvision) | BSD 3-Clause; they were trained on ImageNet, whose pictures are for research |
| COCO annotations, LVIS annotations | CC BY 4.0 |
| COCO photos | those of Flickr, one per photo. The dataset script writes each photo's licence into `scenes.jsonl` |
| the picture above | CC BY-SA 2.0; its photos are listed in [CREDITS.md](docs/images/CREDITS.md) |

Weights and photos are downloaded, never committed.

## References

- Hotelling, *Relations between two sets of variates*, 1936: canonical correlation analysis.
- Finlayson and Trezzi, *Shades of gray and colour constancy*, 2004: the colour of a scene's light.
- Gortler, Grzeszczuk, Szeliski and Cohen, *The lumigraph*, 1996: pull-push, how holes in objects are filled.
- Bouma, *Normalized (pointwise) mutual information in collocation extraction*, 2009: which things appear together.
- Sandler et al., *MobileNetV2*, 2018. Liu et al., *A ConvNet for the 2020s* (ConvNeXt), 2022.
- Perez et al., *FiLM: visual reasoning with a general conditioning layer*, 2018: how light and pose steer the blocks.
- Bohan, *TAESD, a tiny autoencoder for Stable Diffusion*, and its variant for the latent space of FLUX.1.
- Kirillov et al., *Panoptic segmentation*, 2019. Gupta et al., *LVIS*, 2019. Lin et al., *Microsoft COCO*, 2014.

Own ideas, tested only here: purpose as the part of a look that CCA finds explained by the scene; the tilt modulo 90° as a
pose that a car and a tree share; the frozen encoder applied after placement.
