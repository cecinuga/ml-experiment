# Dataset guide: COCO 2017 to train, other datasets to test

Which real photos fit this project, how to download them, and how to check that they arrived whole. Run
every command from the version folder (`domain-generalizable-segmentation.v0.1/`). The files go into
`../datasets/`, shared by the whole repository and ignored by git.

**Contents:** [The short answer](#the-short-answer) · [Why COCO fits](#why-coco-fits) ·
[Where it does not fit](#where-it-does-not-fit) · [Download](#download) · [Check it](#check-it) ·
[Test sets from unseen domains](#test-sets-from-unseen-domains) · [Rules of a fair test](#rules-of-a-fair-test) ·
[Licences](#licences) · [What the code still needs](#what-the-code-still-needs) ·
[How this was checked](#how-this-was-checked)

## The short answer

* **Train on COCO 2017, with its panoptic labels.** 118,287 everyday photos of very different places, with a
  mask for each object. No registration.
* **Tune on COCO `val2017`** (5,000 photos): thresholds, loss weights, when to stop.
* **Test on datasets the network never saw**: GOOSE for forests and off-road, Cityscapes for cities and
  parked cars, ADE20K for rooms and landscapes.

`scripts/train.py` cannot read any of them yet: today it trains on drawn scenes only. The last sections list
what is missing.

## Why COCO fits

A network generalizes to a new domain when what it learned holds there too. Training cannot see the new
domain, but it can make shortcuts fail: if cars always come with grey asphalt, "grey below" is a fine clue
for a car, and nothing in the loss objects. If cars also come on grass, on snow and in a painted garage,
that clue stops paying, and the shape of the car is what remains. So the dataset needs **many different
contexts for the same object**, more than it needs many photos of one place. A driving dataset has thousands
of photos, but nearly one context.

The task adds three needs: a mask per object and not only per class, photos of all the target scenes, and a
download that anybody can repeat. COCO has all three. Its labels do not say "this is a forest", so the
scenes were counted from the labelled area of each photo (a photo can count twice, or not at all):

| Scene | How it was recognised, as a share of the photo's area | `train2017` | `val2017` |
|---|---|---|---|
| Room | walls, floor, ceiling, cabinets, rugs over 30%; under 5% road, sky, grass, trees | 21,097 (17.8%) | 877 |
| Landscape | sky, water, mountain, grass, earth, sand, snow, rock over 70% | 14,052 (11.9%) | 610 |
| City | road, pavement, buildings over 30%, with road over 5% | 7,141 (6.0%) | 308 |
| Forest | trees over 40% | 5,363 (4.5%) | 232 |
| Car park or queue | 5 or more cars, trucks or buses (a count, not an area) | 4,450 (3.8%) | 207 |

These are rough rules, not ground truth: "forest" also catches a park with large trees.

**The masks suit this method.** The network finds objects by voting for their centres, which could fail on
real shapes: two objects can share a centre, and the centre of a ring lies outside it. So 600 photos of
`val2017` were turned into training targets, and the targets were grouped back into objects, as if by a
network that makes no mistake. 99.3% of the 4,487 objects came back, with their masks intact. Those lost
have a median area of 6 pixels (the grouping drops anything under 8). On these photos, then, the error will
come from what the network learns, not from the grouping.

## Where it does not fit

* **Trees are not objects in COCO.** They are one region called `tree-merged`, like the sky. A network
  trained on it finds the deer, the hiker and the bench in a forest, but never separates one tree from the
  next. That takes labels with single trunks: GOOSE has them (below).
* **Unlabelled does not mean empty.** COCO names 80 kinds of object. A lamp post is not among them, and on
  average 9.4% of a photo's area has no label at all (`val2017`). Taught as background, those pixels punish
  the network for finding real objects, which is the opposite of finding unknown ones. **The loss must skip
  them.** This is why this guide uses the *panoptic* files and not the better known `instances_*.json`: they
  give one label per pixel, and tell "labelled as wall" from "nobody labelled this". Their masks also never
  overlap, and are plain PNG images, so they need no extra library.
* **Small objects are many.** 42% of the objects cover less than 32 × 32 pixels, in photos of about 640 ×
  480. At the 64 × 64 pixels of the drawn scenes they would vanish; train on crops of 256 pixels or more.
* **One kind of photography.** These are photos that people chose to put on Flickr, taken mostly by hand and
  in good light (a general impression, not a count). Do not expect them to teach night, fog or aerial views:
  that is what the style augmentations are for.

## Download

Needs `curl`, `unzip` and `md5sum`. An interrupted download continues where it stopped if you run the same
command again.

**Start here: `val2017`, 1.7 GB to download.** It is enough to write and test a loader, and you need it
anyway.

```bash
mkdir -p ../datasets/coco
(
  set -e
  cd ../datasets/coco
  base=https://s3.amazonaws.com/images.cocodataset.org
  curl -fC - --retry 5 -O $base/zips/val2017.zip
  curl -fC - --retry 5 -O $base/annotations/panoptic_annotations_trainval2017.zip
  echo "442b8da7639aecaf257c1dceb8ba8c80  val2017.zip" | md5sum -c
  echo "4170db65fc022c9c296af880dbca6055  panoptic_annotations_trainval2017.zip" | md5sum -c
  unzip -qn val2017.zip
  unzip -qn panoptic_annotations_trainval2017.zip 'annotations/*'
  unzip -qn annotations/panoptic_val2017.zip -x '__MACOSX/*' -d annotations
)
```

**Then the training photos, 19.3 GB more.** Have about 45 GB free: the archives and the unpacked files live
side by side until you delete the archives.

```bash
(
  set -e
  cd ../datasets/coco
  curl -fC - --retry 5 -O https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip
  echo "cced6f7f71b7629ddf16f17bbcfab6b2  train2017.zip" | md5sum -c
  unzip -qn train2017.zip
  unzip -qn annotations/panoptic_train2017.zip -d annotations
)
```

You should end up with:

```text
datasets/coco/
├── train2017/                    118,287 photos (.jpg)
├── val2017/                      5,000 photos
└── annotations/
    ├── panoptic_train2017.json   what each region is: its id, its class, whether it is a crowd
    ├── panoptic_train2017/       118,287 label images (.png), one per photo
    ├── panoptic_val2017.json
    └── panoptic_val2017/         5,000 label images
```

The address is the storage behind COCO's own download page (`images.cocodataset.org`), in the form that
supports HTTPS.

## Check it

In a label image the colour of a pixel is the number of its region: `red + 256 × green + 65536 × blue`, and
0 means unlabelled. This reads `val2017` the way a loader would, and passes the first photos through this
project's own target maker:

```bash
uv run python - <<'PY'
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sfunet.instances import instance_targets

root, split = Path("../datasets/coco"), "val2017"
labels = json.loads((root / f"annotations/panoptic_{split}.json").read_text())
things = [c["id"] for c in labels["categories"] if c["isthing"]]        # the 80 kinds of object
class_of = {c: i for i, c in enumerate(things, start=1)}                # COCO's ids have gaps; 0 = background


def read(entry):
    """One photo: pixels, object map (0 = none), object -> class, and the pixels that the loss must skip."""
    name = Path(entry["file_name"]).stem
    photo = np.asarray(Image.open(root / split / f"{name}.jpg").convert("RGB"))
    colour = np.asarray(Image.open(root / f"annotations/panoptic_{split}/{name}.png").convert("RGB"))
    region = colour.astype(np.int64) @ [1, 256, 65536]
    objects, classes, skip = np.zeros(region.shape, np.int64), {}, region == 0
    for s in entry["segments_info"]:
        if s["iscrowd"]:                                                # a group nobody separated
            skip |= region == s["id"]
        elif s["category_id"] in class_of:
            classes[len(classes) + 1] = class_of[s["category_id"]]
            objects[region == s["id"]] = len(classes)
    return photo, objects, classes, skip


photos = len(list((root / split).glob("*.jpg")))
print(f"{photos} photos, {len(labels['annotations'])} label images, {len(things)} kinds of object")
for entry in labels["annotations"][:3]:
    photo, objects, classes, skip = read(entry)
    heat, offset, distance = instance_targets(objects[None])
    print(f"{entry['file_name']}: {photo.shape}, {len(classes)} objects, {skip.mean():.1%} to skip, "
          f"targets {tuple(heat.shape)} {tuple(offset.shape)} {tuple(distance.shape)}")
PY
```

It should print:

```text
5000 photos, 5000 label images, 80 kinds of object
000000000139.png: (426, 640, 3), 20 objects, 3.7% to skip, targets (1, 1, 426, 640) (1, 2, 426, 640) (1, 1, 426, 640)
000000000285.png: (640, 586, 3), 1 objects, 2.8% to skip, targets (1, 1, 640, 586) (1, 2, 640, 586) (1, 1, 640, 586)
000000000632.png: (483, 640, 3), 17 objects, 6.6% to skip, targets (1, 1, 483, 640) (1, 2, 483, 640) (1, 1, 483, 640)
```

## Test sets from unseen domains

COCO's own validation photos come from the same source as its training photos, so a good score there says
nothing about generalization. These come from elsewhere, and each covers scenes of the goal:

| Dataset | Scenes | Separate objects | Access | Use it for |
|---|---|---|---|---|
| [GOOSE](https://goose-dataset.de/docs/setup/) | forest tracks, fields, off-road, all seasons (Germany) | 26 classes, **tree trunks**, rocks, poles and cars among them | direct, 2.9 GB for the 962 validation photos | forests |
| [Cityscapes](https://www.cityscapes-dataset.com/) | streets of 50 cities, with parked cars | people, riders and 6 kinds of vehicle | free account | cities, rows of parked cars |
| [ADE20K](https://ade20k.csail.mit.edu/) | rooms, streets, landscapes; 2,000 validation photos | every object, exhaustively | [on request](https://ade20k.csail.mit.edu/request_data) | rooms, landscapes |
| [FinnWoodlands](https://github.com/juanb09111/FinnForest) | Finnish forest | 2,562 tree trunks, by species | Google Drive | forests, a second opinion |

GOOSE needs no account. Its validation split is enough for a test (5.6 GB of disk with the archive):

```bash
mkdir -p ../datasets/goose
(
  set -e
  cd ../datasets/goose
  curl -fC - --retry 5 -O https://goose-dataset.de/storage/goose_2d_val.zip
  echo "902b2596e3c7d4b0fde508fb39ab360b  goose_2d_val.zip" | md5sum -c        # taken in December 2026
  unzip -qn goose_2d_val.zip
)
```

It is a hard forest test: 25,301 separate tree trunks, in 819 of the 962 photos, half of which show 24 or
more. For each photo of 2048 × 1000 pixels:

* `images/val/<drive>/*_windshield_vis.png` is the colour photo. The `*_nir.png` beside it is near infrared:
  leave it out.
* `labels/val/<drive>/*_instanceids.png` holds the number of the object at each pixel, 0 for none. The numbers
  are unique in a photo.
* `labels/val/<drive>/*_labelids.png` holds the class, named in `goose_label_mapping.csv`. The column
  `has_instance` tells the classes that have separate objects.

Trunks are thin, so image size matters more here. In the grouping test above, on 100 of these photos at half
size, 99.3% of the objects of 32 pixels or more came back, but only 95.3% of all of them.

Cityscapes asks for your account's name and password in the terminal:

```bash
mkdir -p ../datasets/cityscapes
uvx --from cityscapesscripts csDownload -d ../datasets/cityscapes gtFine_trainvaltest.zip leftImg8bit_trainvaltest.zip
```

**To train on more than COCO**, the closest match is
[EntitySeg](https://github.com/adobe-research/EntitySeg-Dataset): 33,227 photos collected from many domains
on purpose, with a mask for everything in them, named or not. It attacks COCO's main weakness here. It is
not the first choice because its photos are a list of web links with unchecked licences, it allows
non-commercial research only, and only 11,580 of its photos have class names.

## Rules of a fair test

* **The test domains stay out of every choice.** Not only out of the training photos: a threshold tuned on
  Cityscapes makes Cityscapes a seen domain. Tune on `val2017`, then score each test set once.
* **Compare names only where both datasets have them.** COCO has no "tree trunk", so a class-aware score on
  GOOSE would count correct finds as errors. Use the class-aware PQ for shared classes (person, car, truck,
  bus, bicycle, motorcycle) and the class-agnostic PQ for the rest.
* **A lower score has two causes.** The photos look different (the domain shift you want to measure), and
  the annotators followed different rules: ADE20K labels every object, COCO only its 80 kinds. To tell them
  apart, always score the plain U-Net beside SF-InstUNet. The rules hit both equally; the difference between
  them is the part you can credit to the design.
* **A cheap first experiment needs COCO alone.** Leave one scene out: train without the forest photos of the
  table above, test on them, and compare with a network that saw them. The label rules stay the same, so
  what is left is the scene. It is a proposal, not run yet.

## Licences

| Dataset | Labels | Photos |
|---|---|---|
| COCO 2017 | CC BY 4.0 | not owned by COCO: each photo keeps the Flickr licence of its author, listed in `instances_*.json`. About 69% of `train2017` forbids commercial use |
| GOOSE | CC BY-SA 4.0 | CC BY-SA 4.0 |
| Cityscapes | non-commercial, no redistribution | the same |
| ADE20K | BSD 3-Clause | non-commercial research and education |
| EntitySeg | Adobe Research License: non-commercial research | not owned by its authors: check each source |

For research and study all of them are fine. Before you sell something trained on them, get advice: the
terms of the photos are the difficult part, not those of the labels. Never commit photos to this repository,
which is public.

## What the code still needs

1. **A loader** like `read` above, with random crops and scales in place of `sfunet/scenes.py`.
2. **Losses that skip pixels.** `sfunet/losses.py` scores every pixel now; the `skip` map has to remove
   unlabelled areas and crowds from the class, centre and distance terms.
3. **81 outputs in the class head** (80 kinds of object and the background) instead of the drawn scenes'
   few.
4. **A GPU, and probably a pretrained convolutional encoder.** A forward pass takes 0.29 s at 854 × 480 on
   the 4-core CPU used here. Scaled to COCO's size, that is about 7 hours for one pass over `train2017`,
   before any learning.

Training on labels is this project's exception to the repository's rule of learning without them; the
[README](../README.md) says why.

## How this was checked

On 23 December 2026, on Linux.

* **COCO:** the first block and the check were run as written, and so was the unpacking of the training
  labels (118,287 images). `train2017.zip` was downloaded in full for its checksum and its file list was
  read (118,287 photos, 19.3 GB unpacked), but it was not unpacked. The scene counts, the licence shares and
  the unlabelled area were counted in the label files, not taken from papers.
* **GOOSE:** the block above was run as written, and the counts come from its files. They differ slightly
  from the paper, which gives 960 validation photos and 24 classes with separate objects. The checksum was
  taken from this download, because the authors publish none on the pages read for this guide.
* **Cityscapes, ADE20K, FinnWoodlands, EntitySeg:** not downloaded. What is written here comes from their
  own pages and papers. The Cityscapes command was tried only up to its help text.

Sources: [COCO](https://cocodataset.org/) and [its terms, as quoted by a
mirror](https://huggingface.co/datasets/shunk031/MSCOCO); GOOSE [paper](https://arxiv.org/abs/2310.16788),
[file layout](https://goose-dataset.de/docs/dataset-structure/) and
[licence](https://github.com/FraunhoferIOSB/goose_dataset#license); Cityscapes
[licence](https://www.cityscapes-dataset.com/license/) and
[tools](https://github.com/mcordts/cityscapesScripts); ADE20K [terms](https://ade20k.csail.mit.edu/terms);
FinnWoodlands [paper](https://arxiv.org/abs/2304.00793); EntitySeg [paper](https://arxiv.org/abs/2211.05776)
and [licence](https://github.com/adobe-research/EntitySeg-Dataset/blob/main/LICENSE.md).
