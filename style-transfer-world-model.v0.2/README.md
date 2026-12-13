# STWM v0.2: style transfer entity by entity

**Split the clip and the painting into the things they show, match them up, and give each thing in
the clip its own piece of the painting's style. Still no labels, no attention, and the same 1.3
million trained weights as v0.1.**

[STWM v0.1](../style-transfer-world-model.v0.1) restyles a video after one painting by moving the
clip's latent features with one affine map: the same map for every pixel of every frame. That is what
makes it cheap and coherent, and it is also its limit. The sky, a face and the grass all get the same
correction, so the painting's palette lands on the clip as one global shift, ignoring where one object
ends and the next begins. v0.2 keeps the encoder, the decoder and the closed-form transport of v0.1,
and puts one step in front of the transport: it cuts the clip and the painting into **entities**,
regions that hang together in latent space, finds which entity of the painting each entity of the clip
should borrow its style from, and moves each one with its own map.

![The paragliding test clip: input frames, the entities found in them, and the restyled frames, after a painting whose own entities are shown on the left](docs/images/result-entities.jpg)

*Rows, top to bottom: four frames of a test clip the model never saw in training; the entities v0.2
finds in them (a space-time tree over 16-frame windows, 8 entities per window, ids carried from window
to window), with the painting's own entities on the left, each tinted in the colour of the clip entity
that takes most of its style from it; v0.1's single map; v0.2 with its default settings. α = 0.6.
Video: DAVIS 2017. Painting: Jean Hey, "Saint John the Evangelist", Art Institute of Chicago, public
domain.*

This page explains what v0.2 does, why each step is built the way it is, what it costs, and what the
measurements say about it so far, including what does not work yet. It ends with how it was tested
and how to reproduce the numbers. The commands live in the [usage guide](docs/usage.md).

**Contents:** [The problem](#the-problem) · [Original ideas](#original-ideas) ·
[How it works](#how-it-works) · [The model in numbers](#the-model-in-numbers) ·
[What works and what does not (yet)](#what-works-and-what-does-not-yet) ·
[Where it goes next](#where-it-goes-next) · [The shared code](#the-shared-code) ·
[References](#references) · [How it was tested, and how to reproduce it](#how-it-was-tested-and-how-to-reproduce-it)

## The problem

v0.1 describes the whole clip with one Gaussian (the mean and covariance of every latent vector of
every frame), the painting with another, and moves the first onto the second with the optimal
transport map between them. Mean and covariance say which features occur and which occur together,
but not *where*. So when the painting has a dark lower half and a bright sky, the map does not know
that the clip's sky should go to the painting's sky: it only knows that, overall, the clip should
end up with the painting's spread of colours and textures.

Two things were tried inside v0.1 to get more local behaviour, and neither changed much:

* **Multi-band transfer** split each frame into blur bands, encoded each, and fitted one map per band.
  The bands' means add up to the same total shift, and the colour finish pins the same palette, so the
  outputs looked almost the same as the single map (about 10 grey levels apart on average, most of it
  in large, flat patches).
* **A bigger α** only pushes the same global map further, and flicker grows with it.

The missing ingredient is *which part goes where*. That is a grouping problem before it is a style
problem, and it is the one v0.2 takes on.

## Original ideas

The design starts from two ideas that came before any code, and it is worth keeping them apart from
what was added to make them work:

* **Cut the entity tree** (the starting proposal). Encode the frame with a convolutional encoder,
  connect neighbouring latent cells into a graph, merge them bottom-up into a tree with Ward's
  criterion, cut the tree at some level, and transfer the style node by node. Every piece of v0.2's
  grouping is this proposal; what was added is how to make it hold still over time (space-time trees
  on windows of frames, linked along the optical flow) and how to choose the cut.
* **Solve it on the JEPA side.** World models in the JEPA family learn by predicting the latent of one
  part of the scene from another. Where the prediction is easy, the two parts belong together; where
  it fails, there is a boundary. The idea is to let that predictability, and not raw colour, decide
  what an entity is. v0.2 turns it into a small neighbour predictor whose error becomes the edge
  weight of the tree (the predictability affinity below).

And one idea from v0.1 that v0.2 keeps on purpose: the **two-term trade-off** solved in closed form.
Every entity still moves along a straight optimal-transport path with the same α knob, so with one
entity on each side v0.2 *is* v0.1, bit for bit.

## How it works

![STWM v0.2 architecture: two trees, mixture transport, soft memberships, decoder and colour finish](docs/images/stwm-v02-architecture.svg)

The clip still goes through the pipeline twice. In the first pass the frozen encoder reads every
frame; v0.2 also builds a tree over each window of frames, cuts it into entities, and collects each
entity's statistics over the whole clip. The painting gets a tree of its own. The entities are then
matched, and one map per clip entity is fitted, once for the clip. In the second pass each frame's
entity labels are softened into memberships, every latent cell is moved by the blend of its entities'
maps, and the decoder renders the result. The encoder, the decoder, the transport formula and the
colour finish are v0.1's, unchanged; a decoder trained for v0.1 works here as it is.

### 1. Entities: a merge tree over the latent grid

Every latent cell (one 192-channel vector per 8 x 8 pixels) is a node. Edges join each cell to its 4
neighbours. **Ward's method** then merges, again and again, the two *neighbouring* groups whose merge
adds the least within-group variance:

$$\Delta(a, b) = \frac{n_a\,n_b}{n_a + n_b}\,\lVert \mu_a - \mu_b \rVert^2$$

where $n$ is a group's number of cells and $\mu$ its mean latent. The merges form a binary tree; an
entity is a node of it. Ward is the natural choice here for a reason that goes beyond taste: what the
transport step consumes is each entity's mean and covariance, and Ward is exactly the criterion that
keeps groups well summarised by their mean (it greedily minimises the total within-group sum of
squares). Restricting merges to neighbours stops the "chaining" that plain similarity thresholds suffer
from, where two far-apart regions of the same colour get glued together.

**Fast and exact.** A 480p frame has about 5,000 cells and a 16-frame window about 100,000. The tree
is built in two stages: scikit-learn's compiled Ward merges the cells into 512 small regions, and the
top of the tree, from those regions down to one, is built exactly on the regions' adjacency graph.
Ward's merge cost depends only on the two groups' sizes and means, so the two stages give *the same
tree* as running Ward all the way (a test checks this). The second stage is where a boundary term can
enter (section 5).

**Holding still over time: space-time trees.** A tree per frame would relabel the scene every
frame: measured on three DAVIS clips, only 69 to 82% of cells stayed in the same entity from one
frame to the next. v0.2 builds one tree per window of 16 frames instead. Inside a window, each cell is
also linked to the cell its optical flow lands on in the next frame, so an entity is a tube through
space and time, and the same probe kept 93 to 99% of cells in place. Neighbouring windows share 4
frames; their entities are matched on those frames by overlap (the Hungarian algorithm), so ids carry
on across the whole clip.

**Where to cut.** Three ways, all on the same tree: a fixed number of entities (8 by default), every
merge below a height, or automatically at the largest jump in merge cost, the level that persists
longest. Small entities are lifted into their parent: on the painting side an entity needs at least
192 cells to give a full-rank 192 x 192 covariance, which is why paintings are now encoded at 512
pixels instead of 256 (about 5,600 cells).

### 2. Matching entities: mixture optimal transport

Now each side is a mixture of Gaussians, one per entity: $N(\mu_k, \Sigma_k)$ with weight $a_k$ (its
share of the clip's cells) on the clip side, $N(\mu_l, \Sigma_l)$ with weight $b_l$ on the painting side.
Which clip entity should take its style from which painting entity? v0.2 uses the **mixture
Wasserstein distance** of Delon and Desolneux: the cost of sending clip entity $k$ to painting entity
$l$ is the squared W2 distance between their Gaussians, and the plan $\pi$ is the cheapest one whose
rows sum to $a$ and columns to $b$:

$$\min_{\pi \ge 0} \sum_{k,l} \pi_{kl}\, W_2^2\big(N(\mu_k,\Sigma_k),\, N(\mu_l,\Sigma_l)\big) \quad \text{s.t.} \quad \textstyle\sum_l \pi_{kl} = a_k,\ \sum_k \pi_{kl} = b_l$$

It is a small linear program (64 unknowns for 8 x 8 entities), solved exactly. The column constraint
matters: without it every clip entity would pick the same nearest painting region, and the output
would collapse to one colour. Two optional terms change the matching: a **position prior** mixes the
distance between where entities sit in the frame into the cost (the sky goes to the top of the
painting), and an **unbalanced** slack lets a painting entity stay partly unused, so a small red
detail in the painting need not be copied onto a big part of the clip.

### 3. One map per entity

Clip entity $k$ gets the average of its pairwise Gaussian maps, weighted by its row of the plan
($w_{kl} = \pi_{kl}/a_k$):

$$T_k(z) = \sum_l w_{kl}\,\big(\mu_l + A_{kl}\,(z - \mu_k)\big)$$

It is still affine, so it moves along the same straight α path as v0.1's map. Two safeguards keep
small entities from producing wild maps. Covariances are **shrunk** toward the whole side's,
$(n_k \Sigma_k + \tau \Sigma)/(n_k + \tau)$, so a small entity stays full rank. And the maps use a
**blend** $(1-\lambda)\Sigma_k + \lambda\Sigma$ of each entity's covariance and the side's: λ = 1 gives
every pair the whole sides' covariances, so every $A_{kl}$ is v0.1's $A$ and the entities differ only
in **where their mean goes**. That is the default ("v0.2a, means only"). λ = 0 gives full per-entity
maps, each with its own contrast and texture correction.

Why default to means only? Because of the **noise gain**. The path's linear part is
$P = (1-\alpha) I + \alpha A$, and frame-to-frame jitter in the latents comes out multiplied by up to
its largest singular value. A narrow clip entity (say, a shadow) matched to a broad painting region
(a busy, high-variance patch) gets a map that stretches some directions a lot: in the probe behind
this design, full per-entity maps reached a gain of 3.7 against v0.1's 2.6, and flicker grew with it.
Moving only the means keeps v0.1's gain exactly, while still sending each entity to its own colours.

**The gain cap.** Since the gain is the suspected source of v0.1's flicker too, v0.2 can cap it: the
singular values of $P$ are clipped at a chosen value (1.5 in the experiments), while the mean still
moves by the full α. This is v0.1's first untested hypothesis turned into a switch, and it can be used
with any number of entities, including one.

### 4. Soft memberships

Hard entity labels change in 8-pixel steps, and a per-entity map applied with hard weights jumps with
them. Three steps with no weights soften them without blurring across real edges:

* **A random walk on the latent grid.** $w_k(x)$ is the probability that a lazy random walk of t steps
  from cell x ends inside entity k. Each step crosses an edge with a probability that falls with how
  different the two cells are, so near a strong boundary the walk rarely crosses and the blend stays
  sharp; it widens only where the boundary is weak. The walk length works as a scale.
* **An average along the flow.** The previous frame's memberships, carried along the optical flow, are
  blended in, so a cell that wavers between two entities does not flip every frame. It uses only
  earlier *input* frames, never earlier outputs, so nothing can snowball.
* **A guided filter**, for the steps that work per pixel (the per-entity colour finish): memberships
  upsampled from the 1/8 grid are refined with the frame itself as the guide, so their edges snap to
  the real outlines.

Every latent cell is then moved by the blend of its entities' maps, $z' = \sum_k w_k(x)\,T_{k,\alpha}(z)$.
With means only, that is v0.1's matrix product plus one shift per cell, so moving the latents costs
almost nothing more than in v0.1.

### 5. The JEPA side: a predictability affinity

The frozen encoder is a masked autoencoder: it was trained to predict hidden *pixels*, so its features
keep local colour and texture. Measured on the BSDS500 benchmark of human segmentations, a Ward tree
on its latents groups only somewhat better than a tree on plain Lab colour (covering 0.534 against
0.491). In other words, out of the box the entity tree is mostly a colour-and-texture tree, not an
object tree.

The JEPA argument says what to add: predict a part's *latent* from its context, and let the
prediction error mark the boundaries. v0.2 does it in the smallest way that keeps the idea: for each
of the 4 directions, a pointwise two-layer network (192 → 96 → 192, 0.15 M weights for all four)
guesses a cell's neighbour from the cell itself. Inside an entity the guess is easy; across a boundary
it fails. Its error on each grid edge becomes the edge's **boundary strength**: merging two regions
costs Ward's $\Delta$ times $(\bar s_{ab} / \tilde s)^\beta$, where $\bar s_{ab}$ is the mean strength
along their shared boundary and $\tilde s$ the median over the frame, and the random walk uses the
same strengths. It is trained self-supervised on the same frames and paintings as the decoder, in a
few minutes on a CPU, and it starts as "the neighbour equals the cell", so every number it logs is
measured against that copy baseline. The idea goes back to boundaries from pointwise mutual
information (Isola et al. 2014), here in a learned latent space.

### 6. The colour finish, per entity

v0.1 finishes with one affine colour map in Lab space (the MKL map), which pins one palette on the
whole frame and so undoes part of any per-entity difference. The per-entity finish keeps the global
spread map, so no entity is stretched into noise, and changes only the mean target: each clip entity
is sent toward the Lab mean of the painting entities it was matched to, and every pixel blends the
entities' shifts with its full-resolution memberships. With one entity on each side it is the global
finish exactly. It is optional (off by default), for a reason the measurements below make clear.

## The model in numbers

v0.2 adds no required weights to v0.1: everything new is closed-form maths or a classical algorithm,
and the one learned addition, the neighbour predictor, is optional.

| Component | Role | Parameters | Weights in RAM | Learns from data? |
|---|---|---:|---:|---|
| **E**, encoder | frames and painting → 192 channels at 1/8 resolution | 1,241,088 | 4.7 MB | no: frozen open weights (ConvNeXt-V2 Tiny, FCMAE, stages 0-1), as v0.1 |
| Latent standardisation | per-channel mean and spread of E's features | 384 numbers | 1.5 KB | measured once, as v0.1 |
| Entity trees | clip (16-frame windows) and painting cut into entities | 0 | | no: Ward's method, optical flow (DIS) |
| Mixture transport | matches entities, one map per clip entity | 0 learned; per clip, one 192 x 192 matrix plus one 192-number shift per entity (means only), or one matrix per entity (full maps) | about 0.3 MB | no: a linear program and closed-form Gaussian maps |
| Memberships | soft entity weights per cell | 0 | | no: random walk, flow, guided filter |
| **D**, decoder | latents → frames, causal | 1,267,459 | 4.8 MB | **yes**: the same checkpoint as v0.1 |
| Colour finish | Lab colour map | 0 learned; 12 numbers per clip (plus 3 per entity with the per-entity finish) | < 1 KB | no: closed form |
| **P**, neighbour predictor (optional) | marks entity boundaries | 148,608 | 0.6 MB | **yes**: self-supervised, about 5 minutes on a CPU |
| **Total** | | **2.51 M** (2.66 M with P) | **9.6 MB** (10.2 MB) | **1.27 M trained** (1.42 M with P) |

**Cost.** On a 4-core cloud CPU at 480p, v0.2 with its default settings takes about 1.2 s per frame
against v0.1's 0.5 on the same machine. Almost all of the difference is the space-time tree: scikit-learn's Ward on the
roughly 100,000 cells of a 16-frame window. Everything else (the flow, the entity statistics, the
linear program, the walk, the mean shift) adds about a tenth of a second per frame. Memory grows by
about the size of one window's latents for the tree (some 80 MB at 480p), on top of v0.1's 1.7 to 2.2 GB
for a short clip. Training the neighbour predictor takes about 5 minutes and under 1 GB of RAM; the
decoder is not retrained.

## What works and what does not (yet)

The design document behind v0.2 set its own gates before any code was written. Here they are, with
what was measured:

| Gate | Why it matters | Result |
|---|---|---|
| with one entity on each side, the output equals v0.1's | v0.2 is a strict extension, not a different model | **pass**: byte-identical clips (tested) |
| the neighbour predictor beats copying the cell by 10% on held-out frames | it has learned what sits next to what | **pass**: 1.75 times less error |
| with the predictor, the tree's BSDS500 covering (ODS) is above 0.56 | the entities follow what people see as objects, not only colour | **pass**: 0.573 (0.534 without it) |
| v0.2's flicker within 10% of v0.1's on both test pairs | per-entity maps must not cost steadiness | **pass, narrowly**: +8% and +9% (+7% and +8% with the predictor) |
| flicker ≤ 1.3 for every test pair (v0.1's gate) | the output is about as steady as the input | **fail**, as in v0.1: 4.0 and 3.3 |
| the per-entity colour finish adds no flicker | it would make the entities' colours really differ | **fail**: +14% and +7% |

### Grouping: the JEPA side works

Covering on 82 BSDS500 validation images (higher is better; 1 means every human region is matched
exactly by one entity). ODS: the best single number of entities for the whole set; OIS: the best per
image; best node: every human region may pick its best node anywhere in the tree.

| Tree built on | ODS | OIS | Best node | At 8 entities | At 16 entities |
|---|---:|---:|---:|---:|---:|
| mean Lab colour of each 8 x 8 block | 0.491 | 0.570 | 0.678 | | |
| the frozen encoder's latents (plain Ward) | 0.534 | 0.600 | 0.709 | 0.521 | 0.451 |
| latents + predictor boundaries, β = 1 | 0.558 | 0.624 | 0.742 | 0.556 | 0.514 |
| **latents + predictor boundaries, β = 2** (default) | **0.573** | **0.632** | **0.745** | **0.569** | **0.555** |
| latents + predictor boundaries, β = 4 | 0.568 | 0.623 | 0.735 | 0.549 | 0.566 |

For scale, gPb-owt-ucm, the classical contour detector BSDS500 was published with, reaches an ODS of
0.59. A predictor with 0.15 M weights, trained for five minutes on two video clips and never on a still
image, moves the tree most of the way there. It also makes the tree far less sensitive to where it is
cut: at 16 entities plain Ward has fallen to 0.451, the predictor's tree is still at 0.555. Image by
image, at 8 entities, it helps on 50 of the 82 images and hurts on 24.

![Three BSDS500 images, each with the predictor's boundary map and the 8-entity cuts of the plain tree and of the predictor's tree](docs/images/grouping-bsds.jpg)

*Columns: the image; the predictor's boundary strength (dark = hard to predict across); 8 entities
from plain Ward on the latents; 8 entities with the predictor's boundaries (β = 2). Top: the forest,
the snow and the coyote come apart cleanly (covering 0.63 → 0.96). Middle: smoke, viaduct and hills
(0.65 → 0.71). Bottom, a failure: on gravel every pebble edge is hard to predict, so the snake no
longer stands out from it (0.53 → 0.41).*

### Time: entities hold still

On the two test clips, 95.4% and 96.7% of latent cells keep their entity from one frame to the next,
following the flow (95.6% and 98.1% with the predictor). Two details made a measurable difference.
The encoder's zero padding makes the outermost ring of cells look alike in every frame, and left in,
that ring became an entity of its own; leaving it out of the tree raised stability from 92.1% to
95.4% on the paragliding clip and cut its flicker from 4.60 to 4.21. And softer memberships (a longer
walk, a stronger average along the flow) cut flicker further, to 3.98, at almost no cost in how much
the entities change the result; they are the defaults.

### Transfer: what each piece costs and buys

Flicker (lower is steadier; 1 = as steady as the input) and the mean difference from v0.1's output
(grey levels, 0 to 255), on the first 32 frames of each test clip at α = 0.6:

| Setting | Flicker, paragliding | Flicker, night race | Differs from v0.1 by |
|---|---:|---:|---:|
| v0.1, painting at 256 pixels (v0.1's default) | 3.30 | 2.90 | 3.2 / 1.8 |
| v0.1, painting at 512 pixels (the reference below) | 3.68 | 3.04 | 0 |
| v0.1 + gain cap 1.5 | **2.95** | **3.03** | 4.2 / 1.4 |
| **v0.2 defaults** (8 x 8 entities, means only, soft memberships) | 3.98 | 3.31 | 8.8 / 5.6 |
| v0.2 + predictor | 3.92 | 3.27 | 9.6 / 4.4 |
| v0.2 + predictor + gain cap 1.5 | 3.27 | 3.24 | 10.7 / 4.6 |
| v0.2, hard entity edges (no walk, no average) | 4.99 | 3.65 | 10.1 / 6.5 |
| v0.2, full per-entity maps | 5.32 | 3.58 | 12.3 / 8.2 |
| v0.2, full per-entity maps + gain cap 1.5 | 3.88 | 3.26 | 10.5 / 8.6 |
| v0.2 + per-entity colour finish | 4.82 | 3.66 | 16.7 / 9.0 |
| v0.2 + position prior 0.5 | 4.07 | 3.47 | 10.5 / 19.3 |

(Hard edges, full maps and the per-entity colour finish were measured with the earlier, less smooth
memberships, 8 walk steps and an average of 0.5; their reference is v0.2 at 4.21 and 3.41.)

What the table says:

* **Per-entity transfer does change the output**, by 6 to 9 grey levels on average against v0.1, and
  the change follows the entities: on the paragliding clip each entity's mean colour moves by up to
  about 8 Lab units from where the single map puts it. It is not a dramatic change, and the reason is
  structural: with means only, every entity shares v0.1's covariance map, and the global colour finish
  still pins one palette on the whole frame. v0.2 decides *where* each colour goes, but within the
  painting's overall palette.
* **It costs some steadiness**, 8 to 9% with the defaults, inside the design's 10% budget. Every
  ingredient that makes entities more independent costs more on paragliding: hard edges (+19%), full
  per-entity maps (+26%, with a noise gain of 4.1 against 2.6), the per-entity colour finish (+14%).
* **The gain cap works, but only where the map's stretch is the problem.** On paragliding it removes a
  fifth of the flicker from v0.1 (3.68 → 2.95) and from v0.2 alike, and makes full per-entity maps
  usable; on night race it does nothing (3.04 → 3.03). So v0.1's first hypothesis holds for one clip
  and not the other: night race's flicker comes from somewhere else, most likely the encoder's
  un-blurred downsampling, v0.1's second hypothesis.
* **The painting's size matters on its own.** Encoding the painting at 512 pixels instead of 256 (needed
  so its entities have enough cells) raises v0.1's own flicker by 11% and 5%: a sharper painting has
  more fine-scale variance for the map to copy.
* **The position prior** (sky to the top of the painting) makes the colours closer to the painting's
  (colour distance closed 0.64 against 0.58 on paragliding) but re-assigns entities so much on night
  race that the output moves 19 grey levels from v0.1, with more flicker.
* **Speed:** about 1.1 to 1.3 seconds per frame at 480p on a 4-core CPU, against about 0.5 for v0.1 on
  the same machine. The space-time tree takes 0.56 to 0.67 seconds of that.

Two limits carry over from v0.1 unchanged: style is still second-order statistics of 8-pixel cells,
so brush strokes larger than a cell are out of reach and a pointwise map cannot add new brushwork; and
everything goes through the same decoder, which renders slightly soft.

## Where it goes next

* **Make the predictor see time.** It predicts neighbours in space only; predicting a cell's
  latent in the *next* frame (along the flow) would make boundaries that move with objects, and could
  weight the tree's flow links the way it weights its spatial edges. And train it on the full data.
* **Find night race's flicker** at its source: an anti-aliased encoder downsampling is the next
  thing to test, since the gain cap rules out the map.
* **Let the colour finish follow the entities without flickering:** carry the full-resolution
  memberships along the flow, as the grid ones already are, before blending colour per entity.
* **Make the tree cheaper:** it is half the run time. The previous window's tree could seed the next
  one, or the first stage could stop at fewer, larger regions.
* **Per-entity texture:** with the gain cap, full per-entity maps flicker less than means-only maps
  did without it (3.88 against 4.21 on paragliding); capped full maps on top of soft memberships are the
  natural next default to test.
* **Benchmark on MPI Sintel**, as planned for v0.1, now with entities.

## The shared code

From v0.2 on, the code that every STWM version runs on lives in one package,
[utils](../utils), at the top of the repository: the encoders, the decoder, the
transport formula, the colour finish, optical flow, data handling, the scores, the training stages,
the benchmark harness and the dataset downloaders. Each version keeps only what is its own (v0.1: the
single-map pipeline and its multi-band experiment; v0.2: the entities). Moving v0.1 onto the package
changed none of its results: its stylised clips, contact sheets, scores and a short training run came
out byte-identical before and after.

## References

* Ward, *Hierarchical grouping to optimize an objective function* (1963): the merge criterion.
* Delon and Desolneux, *A Wasserstein-type distance in the space of Gaussian mixture models* (2020):
  the mixture transport.
* Peyré and Cuturi, *Computational Optimal Transport* (2019): Gaussian maps and the transport path.
* Arbelaez, Maire, Fowlkes and Malik, *Contour Detection and Hierarchical Image Segmentation* (2011):
  BSDS500 and the covering score.
* Isola, Zoran, Krishnan and Adelson, *Crisp Boundary Detection Using Pointwise Mutual Information*
  (2014): boundaries from what predicts what.
* Delvenne, Yaliraki and Barahona, *Stability of graph communities across time scales* (2010): the
  random walk length as a scale.
* He, Sun and Tang, *Guided Image Filtering* (2010).
* Kroeger, Timofte, Dai and Van Gool, *Fast Optical Flow using Dense Inverse Search* (2016).
* LeCun, *A Path Towards Autonomous Machine Intelligence* (2022): the JEPA framing.
* Woo et al., *ConvNeXt V2* (2023): the frozen encoder.
* Pont-Tuset et al., *The 2017 DAVIS Challenge on Video Object Segmentation* (2017): the test clips.

## How it was tested, and how to reproduce it

**The decoder** is v0.1's published checkpoint, unchanged: 20,000 steps on 60 DAVIS clips and 600
public-domain paintings, 19 hours on a desktop CPU (details in
[v0.1's README](../style-transfer-world-model.v0.1/README.md#how-it-was-trained-and-how-to-reproduce-it)).
v0.2 needs no decoder training of its own.

**The neighbour predictor** was trained on very little: the two DAVIS training clips that were at hand
in the test environment (car-roundabout and cows, with the last 15% of each held out), no paintings,
3,000 steps of 8 frames, about 5 minutes on 4 CPU cores. On the held-out frames it predicts a cell's
neighbours with 1.75 times less error than copying the cell, against a gate of 1.1. Trained on the
full data, as its default settings do, it can only see more.

**Grouping** was measured on 82 of the 100 BSDS500 validation images, each against all of its
annotators (four to nine), with the trees built exactly as for a painting (512 fine regions, the
padding ring left out).

**Stylisation** was measured on the two test pairs v0.1 reports (clips and paintings never seen in
training): DAVIS paragliding with Jean Hey's "Saint John the Evangelist", and DAVIS night race with
Sanford Robinson Gifford's "Cows in a Pond at Sunset", each on its first 32 frames at 480p, α = 0.6,
paintings encoded at 512 pixels, on a 4-core cloud CPU. Flicker, edges kept and colour distance closed
are v0.1's scores.

**To reproduce:** set up the folder, download the data (or reuse v0.1's: every version reads the shared
`datasets/` folder at the repository root), copy v0.1's decoder checkpoint (or train one), optionally
train the predictor, then run the stylisation and the grouping measurement on the same pairs and
images, all as described in the [usage guide](docs/usage.md). Every number above
comes out of the scores files those scripts write. The test suite runs on synthetic data in under a
minute and checks, among the rest, that one entity per side reproduces v0.1 bit for bit.
