# Semantic image morphing: a car becomes a dog

![Eight rows. Each starts with the photo of a car and ends with the photo of a dog, with eight drawn pictures between them](docs/images/pairs.jpg)

*The first eight pairs of the test photos in a random order, none picked by hand. The photos are at the ends of each
row. The eight pictures between them are drawn by a network of 2.7 million weights, 10.6 MB, from 128 numbers each.*

A small convolutional network learns to redraw cars and dogs. It never sees a label, a pair or a morph. Walking from the
numbers of a car to those of a dog then gives pictures that belong to neither: the cabin of a pickup truck turns into a
head (second row), and a windscreen into a dark ear (fifth row).

For the other reading of "morph a car into a dog", a car that keeps its shape and wears the dog, see
[version 0.2](../semantic-image-morphing.v0.2).

It works, with two reservations that the [results](#results) put in numbers. The pictures are blurry, because 128
numbers cannot hold a photo. And 93% of a middle picture is still a mix of its two ends, only a much better mix than
fading.

## Why not just fade one photo into the other?

Averaging the pixels of two photos gives a ghost: two transparent pictures on top of each other. A photo of 64 × 64 is a
point in a space of 12,288 dimensions, and photos fill almost none of it. They lie on something like a thin, curved
sheet. The straight line between two points of a curved sheet leaves the sheet at once, and what lies outside is not a
photo of anything.

So the plan is to find coordinates *on* the sheet and to walk in those. An encoder turns a photo into 128 numbers, a
decoder turns 128 numbers into a picture, and the morph is a walk between the numbers of the car and those of the dog.

## What the V in VAE is for

An ordinary autoencoder would do the squeezing, but nothing asks it to make sense *between* two codes. A variational one
adds two things:

- **Every photo gets a cloud, not a point.** The encoder answers with a mean μ and a spread σ, and the decoder is
  trained on a random point of the cloud, `z = μ + σ · noise`. All the points near a code must then decode to nearly the
  same picture, so nothing can jump.
- **All clouds are pulled to the same place**, the standard Gaussian N(0, 1). Without this pull the encoder would move
  the clouds far apart and make them tiny, which is an ordinary autoencoder again. With it cars and dogs share one
  crowded region.

The two pull against each other, and the loss is the bargain:

```
loss = |x − x̂|²  +  β · KL( cloud of x ‖ N(0, 1) )
        redraw the photo     stay near the others: a price per bit that the code carries
```

No labels and no pairs: a car must become itself again, and so must a dog. Nobody ever tells the network what lies
between them.

## Three things worth knowing before the run

**β has a unit.** A decoder that calls its remaining error "noise of variance s²" pays `|x − x̂|² / 2s²`, so β is `2s²`
if the error is *summed* over the picture. β = 1 says: an error of 0.7 per colour, on a scale from −1 to 1, is noise.
With the *mean* error the same model has β = 1/12,288. The specification allows both forms and gives 0.5 to 4 for β.
That range only fits the sum. With the mean, any β above twice the variance of a pixel (about 0.55 here) makes the code
cost more than it can ever save, and the best network is one that ignores its input: the *posterior collapse*. There is
a [test](tests/test_losses.py) with the arithmetic.

**Walk on the arc.** In 128 dimensions a Gaussian has almost nothing near its centre. Its mass sits on a thin shell of
radius √128 = 11.3, and two random points of the shell are at right angles as seen from the centre. The trained codes do
this almost to the letter: they lie 10.7 from the centre, 11.3 with their noise, at 90° to each other. The middle of the
straight line between them (LERP) is only 71% as far out, where the decoder has hardly ever been. The arc (SLERP) stays
on the shell:

```
slerp(a, b, α) = sin((1−α)Ω)/sin Ω · a  +  sin(αΩ)/sin Ω · b        Ω = the angle between a and b
```

**A smooth space is not enough: the decoder has to bend.** This one is not in the specification, and it decides what the
morph looks like. Suppose the decoder only added up patterns, `D(z) = W z + b`. Then

```
D( (1−α) a + α b )  =  (1−α) D(a) + α D(b)
```

which *is* a cross-fade, however smooth and Gaussian the space is. And a VAE trained on squared error has a reason to
end up near there: the best linear one is principal component analysis (Lucas et al., 2019), and photos seen through 128
numbers are blurry enough for sums of patterns to describe them well. So the question to put to a trained network is how
much of the middle picture is *not* a mix of its ends.

## Architecture

The tables of the [specification](docs/specification.md), section 4.

| Part | From → to | Layers | Weights |
|---|---|---|---:|
| `encoder.blocks` | picture 3 × 64 × 64 → 256 × 4 × 4 | 4 × (convolution 4 × 4 with stride 2, batch norm, LeakyReLU 0.2), 32, 64, 128, 256 channels | 690,624 |
| `encoder.mean` | 4,096 → 128 | linear: μ | 524,416 |
| `encoder.logvar` | 4,096 → 128 | linear: log σ² | 524,416 |
| `decoder.project` | 128 → 256 × 4 × 4 | linear | 528,384 |
| `decoder.blocks` | → 32 × 32 × 32 | 3 × (double the size, convolution 3 × 3, batch norm, LeakyReLU 0.2), 128, 64, 32 channels | 387,520 |
| `decoder.paint` | → 3 × 64 × 64 | double the size, convolution 3 × 3, tanh | 867 |
| **all** | | | **2,656,227** |

| | |
|---|---:|
| size on disk, 32-bit floats | 10.6 MB |
| multiply-adds per picture, encoder and decoder | 28 M, 61 M |
| time for a morph of 10 pictures, one core | 21 ms |
| memory of a process that morphs | 0.55 GB |

- 59% of the weights are the three linear layers around the code, and they do 2% of the work. The decoder does more than
  twice the work of the encoder because its convolutions run after the upsampling, on the larger map.
- It doubles the size by repeating pixels and then convolves. A transposed convolution with stride touches some output
  pixels more often than others and leaves a checkerboard.
- The convolutions in front of a batch norm have no bias, since the norm removes it.
- For pictures of 128 × 128 there is one more block on each side and a code of 256: 10.7 M weights and 5.2 times the
  work. Tested for its shapes, not trained on photos.
- Convolutions and linear layers only. No attention, no diffusion, no critic.

## Training

One step ([`training.py`](morphing/training.py)):

1. **Take 64 photos**, half cars and half dogs on average. Mirror each with a chance of one half and cut a random square
   of 90 to 100% of its area.
2. **Encode** them to clouds, **draw** one point from each, and **decode** the points.
3. **Compare** with the photos: squared error, plus β times the KL divergence, plus the perceptual distance if it is on.
4. **Correct** the weights with AdamW, after cutting the gradient to length 1.

β starts at 0 and grows in a straight line over the first 15 epochs. A network that has to be cheap from the first step
learns to say nothing. This one first learns to say something, and then to say it cheaply.

| Setting ([`config.py`](morphing/config.py)) | Value | |
|---|---:|---|
| `model.latent_dim` | 128 | numbers per code |
| `data.image_size` | 64 | |
| `data.flip` | 0.5 | chance of a mirrored photo |
| `data.crop_area` | 0.9 | smallest share of the photo that a training crop covers |
| `loss.beta` | 1 | for the summed error |
| `loss.warmup` | 0.15 | share of the epochs in which β grows |
| `loss.perceptual` | 0 | weight of the VGG16 term; 0.1 in [`perceptual.toml`](configs/perceptual.toml) |
| `train.epochs` | 100 | of 3,960 photos: every dog once, and as many cars, others each time |
| `train.batch_size` | 64 | |
| `train.lr` | 0.001 | at the start |
| `train.lr_min` | 0.00001 | at the end, down a cosine |
| `train.weight_decay` | 0.0001 | |
| `train.grad_clip` | 1 | cuts every single step: the gradients of a summed error are 500 long and more |

**The perceptual term.** Squared error does not care *where* an error is, so the safest answer to "there is fur here,
but which hairs?" is the average of all furs, a blur. The upgrade in the specification adds a second opinion: the
distance between the two pictures as VGG16 sees them, at three depths (edges, textures, small parts). A blur and a fur
are far apart there. It is LPIPS without its learned layer weights. Its average over the picture is about 0.8 after
training, so it is multiplied by the same 12,288 as the summed error. Otherwise a weight of 0.1 to 1 would be worth at
most a thousandth of the loss. With it, a weight of 0.1 already makes it the largest part.

| Run of 100 epochs, Intel Xeon at 2.3 GHz with AMX, bfloat16 | Time | Peak memory of the training process |
|---|---:|---:|
| squared error + KL | 12 minutes on 2 cores | 0.9 GB |
| with the perceptual term | 34 minutes on 4 cores | 1.7 GB |

Each run also has a process of 0.3 to 0.5 GB that reads photos. bfloat16 needs a CPU with AMX and is 2 (without the
perceptual term) to 5 times faster there than ordinary floats.

## The photos

| | train | val | test |
|---|---:|---:|---:|
| cars | 7,786 | 244 | 250 |
| dogs | 1,980 | 248 | 250 |

- **Cars** are from [Stanford Cars](https://ai.stanford.edu/~jkrause/papers/fgvc13.pdf). They fill the photo, so the
  largest square in the middle is enough.
- **Dogs** are from the Oxford-IIIT Pet dataset, which marks the head of 2,498 of them. The square around the head puts
  every face in the same place. That matters more than the number of photos: a morph of a face into a headlight needs
  faces to be somewhere predictable.
- **Balance.** There are four cars per dog. An epoch takes every dog once and as many cars, drawn anew, or the network
  would spend its 128 numbers on cars.
- **No copies.** Both collections hold some photos twice. A training photo that looks like a held-out one is left out,
  by a fingerprint of 256 bits. It also catches different cars in front of the same white wall, and leaves out 118
  photos where about 15 are true copies.

Stanford Cars has the terms of ImageNet, non-commercial research and education. The Oxford pets are CC BY-SA 4.0. The
VGG16 weights, used by the perceptual term and by the check, were trained on ImageNet. None of it is in this repository
except the small examples in the figures.

## Results

Measured on 250 cars and 250 dogs that were never used to train or to choose. Each network was trained twice with other
random numbers, and ± is half the distance between the two.

### Do the ends survive?

| | closeness, PSNR | structure, SSIM | sharpness | nats per code |
|---|---:|---:|---:|---:|
| 128 principal components, no network | 20.5 dB | 0.57 | 0.49 | |
| β = 0.1 | 21.2 dB | 0.61 | 0.56 | 347 |
| **β = 1** | 21.0 dB | 0.60 | 0.50 | 174 |
| β = 4 | 19.6 dB | 0.52 | 0.38 | 77 |
| **β = 1, with the perceptual term** | 20.9 dB | 0.61 | 0.56 | 220 |

*Two runs of the same network differ by less than 0.05 dB. Sharpness: strength of the edges against those of the photo.
A nat is 1.44 bits.*

- **β is the price list the theory promised.** At four times the price a code has less than half the nats, and the
  picture is blurrier.
- **Cheaper codes hardly help.** At β = 0.1 a code spends twice the nats and wins 0.15 dB. The network has not learned
  its photos by heart either: the error on them is the same as on new ones. What is left as the limit is the 128 numbers
  and the small decoder.
- **The network is half a decibel better than principal components**, which take a second to solve. What a convolutional
  network could add is mostly texture, and squared error does not pay for texture.
- **The perceptual term does pay for it.** Eyes, noses and wheels come back for 0.1 dB. β = 0.1 reaches the same
  sharpness, but with 347 nats instead of 220 and with stranger middles, 0.160 against 0.127 in the measure of the
  next section.

### Is the middle more than two pictures on top of each other?

Nobody knows the true picture between a car and a dog, so there is no error to measure, only symptoms. The baselines are
two cross-fades of the *same* two reconstructions. One is plain. The other walks the arc between the pixels instead of
the line, which keeps the contrast.

| Way through the middle | new content | strangeness | sharpness |
|---|---:|---:|---:|
| **with the perceptual term** | | | |
| SLERP | 7.3% | 0.127 ± 0.003 | 0.96 |
| LERP | 6.6% | 0.251 ± 0.014 | 0.60 |
| cross-fade | 0 | 0.225 ± 0.007 | 0.72 |
| cross-fade, contrast kept | 0 | 0.147 ± 0.001 | 1.06 |
| **squared error only** | | | |
| SLERP | 5.3% | 0.146 ± 0.003 | 0.96 |
| LERP | 4.7% | 0.313 ± 0.005 | 0.59 |
| cross-fade | 0 | 0.260 ± 0.001 | 0.72 |
| cross-fade, contrast kept | 0 | 0.160 ± 0.002 | 1.07 |

*New content: the share of the middle picture that no mix of the two ends explains. Strangeness: how far the middles are
from the decoder's pictures of cars and dogs, as VGG16 sees them. 1 is as far as a car is from a dog, and the pictures
themselves score 0. Sharpness: against the ends.*

![Three rows between a white sports car and a beagle: the arc, the straight line, and a cross-fade of the photos](docs/images/ways.jpg)

*The last pair of the figure above. Rows: SLERP, LERP, and a cross-fade of the photos.*

- **Take the arc, not the line.** SLERP keeps the contrast and halves the strangeness. LERP is worse than a plain
  cross-fade of its own two ends: its middle is pale, and it lies where the decoder has hardly been.
- **Most of what SLERP wins is contrast.** The cross-fade that keeps its contrast comes close: 0.147 against 0.127 with
  the perceptual term, 0.160 against 0.146 without. On four other draws of 250 pairs, of training photos, the two were
  even with squared error only, two wins each. With the perceptual term SLERP won three and drew one.
- **β decides what the walk is worth.** From β = 0.1 over 1 to 4 the strangeness of SLERP falls, 0.160, 0.146, 0.123,
  while the cross-fade with contrast stays at 0.16. In a more crowded space the decoder has seen more of what lies
  between. The price is the blur of the first table.
- **The perceptual term helps the middle too**, 0.127 against 0.146, with more content of its own.
- **Is it semantic, then? A little.** 5 to 7% of the middle is something that neither end contains. The rest is a mix, a
  good one: in even steps, with full contrast, and with parts that take over the place of other parts. The decoder has
  bent, but not far from the sum of patterns it could have been.

Nothing in the loss ever looks at a middle picture. That is the first thing to change: a small critic that tries to tell
middles from ends (Berthelot et al., 2019), so that the decoder is asked to draw one thing there. Untested here.

### What was expected, and what came out

Written down before the first run on photos, and measured on the validation photos:

| Expected | Came out |
|---|---|
| β = 1 gives 19 to 21 dB for 60 to 110 nats | 21.3 dB, for 172 nats: a photo has more to say |
| β = 0.1 gives 2 dB more, 2 to 3 times the nats, worse middles | twice the nats and worse middles, but 0.1 dB. The price was not the limit |
| β = 4 costs 1.5 to 2 dB and leaves 40 nats | 1.4 dB, 77 nats |
| SLERP before LERP before the cross-fade | SLERP yes. LERP is no better than the cross-fade |
| the perceptual term makes edges 1.5 times stronger for at most 1 dB | 1.12 times, for 0.1 dB |
| the codes lie much nearer the centre than the shell | wrong. They lie on it, so all 128 numbers are in use |
| cutting the gradient to length 1 happens at every step and does no harm, since AdamW divides by the gradient's size anyway | every step, yes. The loss ends at 595 with it and at 597 without, where two seeds differ by 1 to 2 |

## What differs from the specification

| Specification | Here | Why |
|---|---|---|
| β from 0.5 to 4 for a summed or a mean error | the summed error only | with the mean, that range collapses (see above) |
| perceptual weight 0.1 to 1 | the same numbers, on a distance multiplied by 12,288 | on the bare distance they would do nothing |
| `Conv2d` + `BatchNorm2d` | convolutions without bias | the norm subtracts it: 704 useless weights |
| a quality check by eye | by eye and with numbers, next to two cross-fades | "not a cross-fade" is a claim that can be measured |
| 128 × 128 as an option | the code runs it, nobody trained it | 5.2 times the work |

## Limits

- **64 pixels.** Everything is this small on purpose, so that a CPU can train it in minutes.
- **Two photos in, but a narrow world.** It knows cars from outside and dog faces from the front. Any other photo comes
  out as the nearest thing it can draw.
- **A squeeze to 128 numbers loses the individual.** The dog at the end is a dog of that colour in that pose, not *that*
  dog.
- **No measure says "semantic".** The scores catch four ways to be wrong. Whether a headlight turned into an eye is for
  the reader of the figure to judge.
- **One machine, two seeds**, one split of the photos.

## How it was tested

- 60 tests on drawn pictures and random weights, with known answers: the shapes and the weights of the specification,
  the KL divergence against PyTorch's own, SLERP against its formula and its limits, a cross-fade that must score 0, and
  the two tables above against the code.
- Before the long runs, one batch of 64 photos learned by heart: the squared error fell from 5,176 to 38 without the KL
  term.
- Every choice was made on validation photos. The test photos were scored twice. The first kernel behind "strangeness"
  turned out to depend on which photos were drawn: four draws of training photos moved it by 32%. The present one moves
  by 12%. The order of the rows on the test photos is the same with both.

## References

- The VAE, [arXiv:1312.6114](https://arxiv.org/abs/1312.6114). The weight β: Higgins et al., beta-VAE, ICLR 2017.
- Walking on the arc: White, Sampling Generative Networks, [arXiv:1609.04468](https://arxiv.org/abs/1609.04468).
- A linear VAE is PCA: Lucas et al., [arXiv:1911.02469](https://arxiv.org/abs/1911.02469). Ordinary ones lean the same
  way: Rolinek et al., [arXiv:1812.06775](https://arxiv.org/abs/1812.06775).
- Curved decoders and the shortest way through them: Arvanitidis et al.,
  [arXiv:1710.11379](https://arxiv.org/abs/1710.11379).
- A critic for the middles: Berthelot et al., Understanding and Improving Interpolation in Autoencoders via an
  Adversarial Regularizer, [arXiv:1807.07543](https://arxiv.org/abs/1807.07543).
- LPIPS: Zhang et al., [arXiv:1801.03924](https://arxiv.org/abs/1801.03924). The kernel distance KID: Bińkowski et al.,
  [arXiv:1801.01401](https://arxiv.org/abs/1801.01401).
- Checkerboards: Odena et al., Deconvolution and Checkerboard Artifacts, Distill, 2016.
- Photos: Krause et al., 3D Object Representations for Fine-Grained Categorization, 2013; Parkhi et al., Cats and Dogs,
  CVPR 2012.
- Our own, as far as we know: scoring a morph by the share of its middle that no mix of its ends explains, and the
  cross-fade that keeps its contrast as a control for SLERP.
