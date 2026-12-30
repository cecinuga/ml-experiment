# Semantic image morphing v0.2: the shape of A, the skin of B

![Six pairs of photos and their results: a car that wears a dog, a zebra car, a bus in a cow's hide, a polar bear with a giraffe's coat, a teddy bear with zebra stripes, an elephant upholstered like a couch](docs/images/look.jpg)

*One pass of a network of 1.58 million weights, 6.3 MB. It has never been trained on a car, a dog, a zebra, a bus, a
cow, a bear, a giraffe, a teddy bear or an elephant. These pairs were chosen by hand and used during the work, with the
outlines of the objects given. [Further down](#results) are twelve that nobody chose.*

Take a photo of a car and a photo of a dog. The result should be **the same car, in the same place, with the same
proportions, wearing the dog**: a Frankenstein made of both. Its paint becomes fur and its headlight borrows an eye. The
background of the car's photo stays as it is.

[Version 0.1](../semantic-image-morphing) walks from picture A to picture B through the latent space of a VAE. That
answers another question. Halfway between a car and a dog it draws something with half the outline of each, because
in a VAE the shape and the look of a photo are mixed in the same 128 numbers, and moving one moves the other. It also
only knows cars and dogs. This version takes the two apart, and works on photos of things that it was never trained on.

## The idea, in three questions

**1. Which part of the dog plays the role of the wheel?**

A frozen network, VGG16, describes every little square of a photo, a *cell* of 4 × 4 pixels, by 768 numbers. It was
trained to name objects, but nobody asks it for names here. Cells that look alike and sit in similar surroundings get
similar numbers, and that also holds for things it has no name for.

Comparing those numbers directly has a flaw. Every cell of the car says, above all, "metal", and that part of the answer
is no help in choosing between the cells of a dog. So the mean of the whole object is subtracted first. What is left is
how a cell *differs from the rest of its own object*. A headlight is "small, round, shiny, unlike the rest". So is an
eye. Without this step the car uses a fifth fewer different cells of B and gets less of its colours
([measured below](#what-each-part-is-good-for)).

```
role(cell) = normalise( features(cell) − mean of the features over the object )
match(i)   = argmax over the cells j of B:   role_A(i) · role_B(j)
```

**2. How large are the pieces?**

If each cell chooses alone, neighbours choose cells from all over the dog and the car is covered in confetti: the right
colours, no fur. A stripe is only a stripe if the cells next to it come along. So a cell does not ask "who looks like
me?" but "where does my whole neighbourhood fit best?", and adds up the similarities of its neighbours *shifted
together*:

```
S'(i, j) = Σ_d  w(d) · S(i + d, j + d)          d = all shifts of up to `pieces` cells, w falls to 0 at the rim
```

Two neighbours in A share almost all terms of that sum, so most of the time they pick two neighbours in B. `pieces` is the
size of Frankenstein's patches: 0 gives crumbs, 5 whole eyes and stripes, 10 half a face. It has a closed form and
nothing to learn. (Written as a table over all pairs of cells, it is a blur along the diagonals. It is separable, like
every blur with a square window, and that makes it fast.)

**3. How do the patches become a car again?**

Copying the chosen cells gives a mosaic. The material is perfect, because these *are* the dog's pixels. But there is a
seam around every piece, and the car's lines are gone: no doors, no windscreen. The **painter**, the only part that is
trained, repaints it. It sees the mosaic and the dog's features at three sizes, and it sees A only as *lines*: light and
dark after a local contrast normalisation, and deep features after instance normalisation, which removes the strengths
that carry the style. No colour of A ever reaches it.

One number, `keep`, multiplies everything that the painter sees of A. At 0 it is blind to A and can only heal the seams.
At 1 it sees every fold. That makes it a knob between "more A" and "more B", and the painter learns all its positions at
once, because each training pair draws its own.

## What "same shape, other material" means as a number

This is the heart of it. Nobody has a photo of the car that wears the dog, so there is no right answer to train on. What
can be written down is what the answer must satisfy:

- **It looks like B.** Each place has the features of the cell that was copied there. Every patch has a twin somewhere in
  B, *and* every patch of B has a twin in the picture. With the first half alone, the cheapest answer is to paint
  everything with the one easiest patch.
- **It is built like A.** Comparing the picture with A directly would pull the metal back in. Instead compare *relations*:
  take 400 places and write down how similar each is to each other one, in A and in the picture. If the two tables
  agree, the shape is the same.

```
table(x)[p, q] = cosine( features of x at place p,  features of x at place q )
shape loss     = mean | table(picture) − table(A) |
```

The left door of a car is like its right door, and unlike its window. In a car made of fur that is still true. Change
the material of *everything* and the table does not move; move a window and it does. The idea is from
[STROTSS](https://arxiv.org/abs/1904.12785) (Kolkin et al., 2019), and there is a [test](tests/test_losses.py) that
shows both halves.

One can minimise these losses for a single pair by changing the picture itself, step by step. That is the *slow way*
(`--slow`): it needs no training at all, and 11 seconds per picture. The painter learns to jump near that minimum in one
pass.

## Why it works on things it has never seen

The painter never learns what a dog is. It learns two things that are the same for all objects: how to heal the border
between two patches, and how to draw a given line in a given material. The material arrives with the photo of B, at the
moment of use, like the paint on a palette. That is the whole difference to version 0.1, whose decoder has to carry
every fur and every bumper in its own weights.

To check it rather than believe it, 13 kinds of things are kept out of the training: car, dog, zebra, giraffe, bus,
elephant, bear, teddy bear, airplane, vase, orange, cow and motorcycle. A photo with one of them anywhere, even small in a
corner, is not used. This goes by COCO's labels, and those miss a few things in the background.

Another thing must be said. VGG16 has seen ImageNet, and ImageNet has cars, dogs and zebras. So "never seen" is
strictly true for the painter, and for the frozen describer only of kinds that ImageNet lacks, such as the giraffe.

## Architecture

| Part | What it does | Weights |
|---|---|---:|
| `Features` | VGG16 up to its tenth convolution, frozen | 7,635,264 |
| matching, copying, object finder | closed forms: products, sums, one eigenvector | 0 |
| `enter_quarter` | 64 × 64 cells: features of B's copied cells, A's lines, `keep` → 128 channels | 196,864 |
| `at_quarter` | 4 residual blocks of two 3 × 3 convolutions | 1,180,672 |
| `enter_half`, `at_half` | doubled, plus B's copied features and A's lines at that size, 2 blocks of 64 channels | 164,224 |
| `enter_full`, `at_full` | doubled again, plus the mosaic itself, 2 blocks of 32 channels | 41,248 |
| `correct` | what to add to the mosaic: 3 channels | 867 |
| **painter, all** | the only part that is trained | **1,583,875** |

The painter answers with a *correction* of the mosaic, and its last layer starts at zero. So before the first training
step it returns the bare patches, and it never has to learn to copy fur: the fur is already there.

| For two objects at 256 × 256 pixels | |
|---|---:|
| painter on disk, 32-bit floats | 6.3 MB |
| VGG16 on disk (the part that is used) | 30.5 MB |
| multiply-adds: describe A, B and B's mirror image; paint | 55 G; 11 G |
| time: describe and match; paint; four cores of an Intel Xeon at 2.3 GHz | 0.80 s; 0.21 s |
| the same with bfloat16, on a CPU with AMX | 0.54 s; 0.16 s |
| peak memory of a process that transfers one pair | 1.5 GB |
| the same at 384 × 384 pixels: the table of all pairs of cells grows with the fourth power | 3.0 GB |

- Convolutions only. No attention: each cell of the result comes from *one* place of B, the best one, and nothing is
  averaged. No diffusion, no critic, no text.
- B is matched together with its mirror image. A dog that looks to the left can then dress a car that points right.
- The objects have to be found first. The [finder](graft/objects.py) needs no labels either: link the cells whose
  features agree, cut the graph in two where the fewest links break (a normalised cut, the second eigenvector of the
  graph's Laplacian), take the side that touches the rim less, and let GrabCut move the outline to the nearest edge.

## Training

One step ([`training.py`](graft/training.py)) takes 8 photos and makes two kinds of pairs:

1. **Two pairs with a known answer.** Cut two different squares out of one photo, turned, scaled, perhaps mirrored. The
   first is the answer. A is the same square in *wrong colours*, a random mix of its channels, some inverted. B is the
   second square. To give the answer back, the painter has to ignore A's colours and fetch the right ones from B, where
   they are in other places. No label, and no pair of photos either.
2. **Six pairs without an answer.** A and B are different photos: a kitchen dressed as a horse. Here the losses above
   judge.
3. Describe, match with a random `pieces` from 0 to 6, copy, paint with a random `keep`, describe the painting, and add
   up the losses. The shape loss is multiplied by `keep`.
4. Correct the painter with AdamW.

The first kind teaches how photos look and the second what the painter is for. In training everything in a photo is its
"object", so not even an outline is needed.

| Setting ([`config.py`](graft/config.py)) | Value | |
|---|---:|---|
| `data.size` | 128 | pixels; used at 256 and more |
| `data.zoom` | 0.5 | smallest share of the photo's short side that a crop covers |
| `data.turn` | 12 | degrees |
| `model.width` | 128 | |
| `model.blocks` | 4 | |
| `loss.same` | 0.5 | weight of the pairs with a known answer |
| `loss.shape` | 8 | times `keep` |
| `loss.texture` | 0.5 | |
| `loss.colour` | 2 | |
| `train.steps` | 2,600 | 20,800 photos, so each of them 1.7 times |
| `train.batch_size` | 8 | |
| `train.same_share` | 0.25 | |
| `train.pieces_max` | 6 | |
| `train.lr` | 0.0005 | after 50 steps of warm-up, then down a cosine |
| `train.weight_decay` | 0.0001 | |
| `train.grad_clip` | 5 | |

A run takes 50 minutes on four cores of the same machine with bfloat16, about 1.2 seconds per step, and 2.1 GB of memory
at its peak, plus a small process that reads photos. There are two runs with different random numbers.

## The photos

| Folder | Photos | What for |
|---|---:|---|
| `train` | 12,000 | of COCO 2017, with none of the 13 kinds |
| `val` | 32 | like those, to watch the training |
| `look` | 10 | the figures here, and the choice of the defaults |
| `test/new` | 104 | an object of one of the 13 kinds, 8 of each, with its outline |
| `test/familiar` | 104 | objects of other kinds, from photos that were not trained on |

COCO's labels decide which photo goes to which folder and are used to score. The training never reads one.
[COCO](https://cocodataset.org)'s photos keep their Flickr licences and its labels are CC BY 4.0. They are downloaded by
a script and are not in this repository, except the small examples in the figures. The weights of VGG16 are
torchvision's, trained on ImageNet.

## Results

### Twelve pairs that nobody chose

![Twelve pairs, each with A, B, A recoloured, the bare patches, the painter and the slow way](docs/images/test.jpg)

*The first twelve pairs of the test in a random order, all of kinds that the painter was not trained on.*

There is no right answer to compare with, so the scores measure the two halves of the wish separately. None of them asks
a neural network, because the painter was trained to please one.

- **Lines kept:** where A has its strongest edges, do the edges of the result run in the same direction? 1 = everywhere,
  0 = as often as by chance. New lines elsewhere, such as stripes on a door, cost nothing.
- **Colour** and **pattern:** the share of the distance from A to B that is covered, for the colours and for small
  patches of brightness at three scales. 0 = as far away as A was, 1 = B itself. The pattern ignores contrast, so that
  recolouring does not count.
- **Seams:** how much the brightness jumps at the borders of the cells, compared with inside them. A photo has 1.

| 104 objects of the 13 kinds, each with the look of another kind | Lines kept | Colour | Pattern | Seams |
|---|---:|---:|---:|---:|
| A as it is | 1.00 | 0 | 0 | 1.01 |
| recoloured: the best linear map of the colours, no network | 0.99 | 0.69 | 0.01 | 1.01 |
| bare patches, no painter | 0.38 | 0.77 | 0.16 | 2.37 |
| painter, `keep` = 0 | 0.48 | 0.75 | 0.22 | 1.13 |
| painter, `keep` = 0.5 | 0.57 | 0.74 | 0.22 | 1.12 |
| **painter, `keep` = 1** | **0.76** | **0.70** | **0.20** | **1.08** |

*Mean of two trained painters, 256 × 256 pixels, outlines from COCO. They differ by less than 0.03 everywhere. The standard error from the choice of the pairs
is 0.02 for lines and colours, 0.04 for patterns, and 0.01 for seams (0.06 for those of the bare patches).*

- **Recolouring is the easy half.** It gets 69% of the colours for free, and nothing of the pattern: a zebra-coloured
  bus is a grey bus.
- **The painter doubles the lines** of the bare patches, from 0.38 to 0.76, for 7 points of colour. The pattern does not
  suffer.
- **A pattern score of 0.2 looks low.** The bare patches are B's own pixels and get 0.16, because the score also sees
  their seams, and because the parts of B arrive in other proportions: a bus has more side than head. It is good for
  comparing rows, not as a percentage of success.

### Does it cost anything to be a stranger?

| Painter, `keep` = 1 | Lines kept | Colour | Pattern | Seams |
|---|---:|---:|---:|---:|
| 104 objects of kinds it never saw | 0.76 | 0.70 | 0.20 | 1.08 |
| 104 objects of kinds it did see, in new photos | 0.77 | 0.72 | 0.17 | 1.07 |

No. The differences are as small as their errors. This is the result that the design was built for: what the painter
learned has nothing to do with the kind of object.

### The slow way

The same losses, minimised for each pair by 60 steps on the picture itself, on 24 of the 104 pairs, both with bfloat16:

| 24 pairs | Lines kept | Colour | Pattern | Seams | Time per pair |
|---|---:|---:|---:|---:|---:|
| painter, `keep` = 1 | 0.77 | 0.71 | 0.11 | 1.07 | 0.7 s |
| slow way, `keep` = 1 | 0.56 | 0.82 | 0.10 | 1.32 | 11.2 s |

I expected the slow way to be the better one, and the painter to be its cheap imitation. It is better at colours only.
The likely reason, not checked: the painter gets A's lines as an input and has practised on pairs with a known answer,
while the slow way has to find the lines again through VGG16, with steps that are small compared with a seam.

### What each part is good for

30 pairs of the ten photos in `look`, `keep` = 1:

| | Neighbours that stay neighbours | Different cells of B used, per cell of A | Lines kept | Colour | Pattern |
|---|---:|---:|---:|---:|---:|
| as it is, `pieces` = 5 | 56% | 0.56 | 0.78 | 0.72 | 0.21 |
| `pieces` = 0: every cell chooses alone | 6% | 0.46 | 0.89 | 0.72 | 0.09 |
| `pieces` = 10 | 72% | 0.63 | 0.68 | 0.72 | 0.29 |
| the object's mean is not subtracted | 54% | 0.44 | 0.78 | 0.65 | 0.20 |

![A car with the look of a zebra, for three sizes of the pieces and three values of keep](docs/images/knobs.jpg)

`pieces` is the stronger of the two knobs. With crumbs there are no stripes left, and with large pieces they wrap around
the whole car. The knob `keep` does most of its work between 0.5 and 1.

### What I predicted, and what happened

Written down before the first training run, for `keep` = 0.5:

| Prediction | Result | |
|---|---|---|
| lines: painter at least 0.6, bare patches at most 0.35 | 0.57 and 0.38 | both missed, in the right order |
| colour at least 0.7 | 0.74 | right |
| pattern at least 0.15 above recolouring | 0.22 against 0.01 | right |
| pattern below the bare patches | above them, 0.22 against 0.16 | wrong: seams count as a wrong pattern |
| seams within 0.05 of a photo's | 0.12 above, and 0.08 with `keep` = 1 | wrong: a trace of the grid is left |
| kinds it never saw within 0.05 of familiar ones | 0.05 at most, for patterns | right |
| `keep` from 0 to 1: more lines, less pattern | 0.48 to 0.76, 0.22 to 0.20 | right about the lines, the pattern hardly moves |
| slow way: 0.1 better at patterns, 30 times slower | no better, 16 times slower | wrong |

`keep` = 0.5 was meant to be the default. On the `look` photos 1 was clearly better, so that is the default now.

## Where it fails

- **Finding the object is the weak part.** On whole photos the finder overlaps COCO's outline by more than 0.7 in 42% of
  the new kinds and 39% of the familiar ones. It likes to take a rock with the bear, or the neighbour's car. A
  box around the object helps, an outline is best. All scores above use COCO's outlines. A pretrained segmenter
  would solve this, at the price of a second set of foreign weights.
- **A's own patterns count as its lines.** A zebra that should look like an elephant keeps its stripes (second row of the
  test figure, right). A lower `keep` removes them, together with the folds.
- **Things that repeat in A repeat B's best answer.** Each window of the zebra bus gets a zebra's head, the same one.
  Nothing in the matching says that a cell of B may only be used so often. Optimal transport would say it, and is the
  first thing to try next.
- **Resolution.** The object is redrawn at 256 × 256 pixels and scaled up. In a large photo it is softer than its
  surroundings.
- **It matches looks, not functions.** A headlight can get an eye because both are small, round and unlike the rest.
  What either of them is for plays no part.

Not tested: people as judges, sizes other than 256 in the scores, video, and another describer than VGG16. Version 0.1 is
not in the tables because it cannot do this task: it redraws whole pictures of 64 × 64, of cars and dogs only.

## Where this comes from

- The task is known as *semantic appearance transfer*: [Splice](https://arxiv.org/abs/2201.00424) (Tumanyan et al., 2022)
  trains one network per pair of photos with the features of a transformer.
- The losses are those of [STROTSS](https://arxiv.org/abs/1904.12785) (Kolkin et al., 2019), and the slow way with its
  Laplacian pyramid too.
- Copying the nearest patches and training a network to turn them into a picture is
  [style swap](https://arxiv.org/abs/1612.04337) (Chen and Schmidt, 2016). [Deep image
  analogy](https://arxiv.org/abs/1705.01088) (Liao et al., 2017) matches with deep features under a constraint that keeps
  neighbours together.
- Instance normalisation as a filter that takes the style out is from [AdaIN](https://arxiv.org/abs/1703.06868) (Huang
  and Belongie, 2017), the object finder from [TokenCut](https://arxiv.org/abs/2202.11539) (Wang et al., 2022) and
  [GrabCut](https://doi.org/10.1145/1015706.1015720) (Rother et al., 2004).
- Put together here, without having seen it elsewhere: the mean of the object as the zero point of the matching, the
  diagonal blur with its one knob, the painter that corrects a mosaic with A as lines only, `keep` as an input that also
  weighs the shape loss, and wrong colours as the source of pairs with a known answer.

How to run all of this is in the [usage guide](docs/usage.md).
