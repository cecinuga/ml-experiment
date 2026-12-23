# A dataset that fits this task

The segmenter is the only part of WorldSwap that learns, so the dataset decides which things of a street can be
replaced at all. A lamp nobody labelled is a lamp that stays a lamp. This page says what the data must have, which
dataset has it, how to download it, how to check it, and how to make it fit your own camera better.

In a hurry? From `world-swap.v0.1/`:

```bash
uv sync --extra dev
uv run scripts/get_street_data.py --train 12000 --val 1000      # 0.7 GB of labels + 2.2 GB of photos, minutes
uv run scripts/show_data.py --whole --class "street lamp"       # look at it: outputs/data.jpg
uv run scripts/train.py --config configs/street-finetune.toml   # train on it (docs/usage.md: where its weights come from)
```

## 1. What "well matched" means here

| The data must have | Why |
|---|---|
| **one mask per object** (instance segmentation) | the runtime follows, removes and replaces *objects*. A semantic mask ("these pixels are pole") glues three poles into one |
| **the things a car park is made of**: lamps, poles, signs, bins, and not only cars and people | the original example, street lamp to tree, dies here with most datasets: COCO's 80 classes have no street lamp |
| **photos of real streets, from many cameras** | one city from one car roof teaches that city and that car roof |
| **an honest "not labelled"** | if lamps were labelled only in some photos, the others would teach "a lamp is background" |
| **a licence you can live with, a size you can train on** | 25,000 photos of 8 megapixels are not for a desktop CPU |

## 2. The pick: COCO photos with two sets of labels

**COCO 2017** gives the photos and complete masks for people, vehicles, traffic lights, hydrants, benches...
**LVIS v1** labels *the same photos* with about 1,200 finer categories, and there they are: `streetlight`, `lamppost`,
`pole`, `telephone_pole`, `street_sign`, `trash_can`, `cone`, `mailbox`. Joined, they cover 30 classes, with plain
HTTP downloads and no account.

Masks per class in the 12,000 training photos that the command above picks:

| from COCO | masks | from COCO | masks | from LVIS | masks |
|---|---:|---|---:|---|---:|
| person | 37,306 | bird | 980 | **pole** | 19,083 |
| car | 14,995 | skateboard | 956 | **sign** | 17,466 |
| traffic light | 5,872 | train | 926 | **street lamp** | 9,615 |
| truck | 2,934 | stop sign | 831 | traffic cone | 4,081 |
| chair | 2,792 | suitcase | 735 | trash can | 2,722 |
| handbag | 2,322 | fire hydrant | 558 | statue | 1,934 |
| motorcycle | 2,175 | parking meter | 393 | barrel | 707 |
| umbrella | 1,980 | dog | 378 | mailbox | 297 |
| bus | 1,903 | cat | 124 | | |
| bench | 1,863 | | | | |
| bicycle | 1,646 | | | | |
| backpack | 1,313 | | | | |
| potted plant | 1,122 | | | | |

The list lives in one place, `STREET` in [`worldswap/classes.py`](../worldswap/classes.py). To add a class, add a row
with its COCO or LVIS category names and its role (height, shape, moves, alive), then download again.

## 3. Download it

```bash
uv run scripts/get_street_data.py                               # every street photo of COCO + LVIS: 26,825
uv run scripts/get_street_data.py --train 12000 --val 1000      # the set used for the numbers in the README
uv run scripts/get_street_data.py --train 2000 --val 200        # a first look
```

| | labels | `--train 2000 --val 200` | `--train 12000 --val 1000` | everything |
|---|---:|---:|---:|---:|
| download | 0.67 GB | + 0.4 GB | + 2.2 GB | + 4.6 GB |
| kept on disk | 0.67 GB | + 0.2 GB | + 1.3 GB | + 2.8 GB |

The middle column was measured: about four minutes on a fast data-centre line with 32 parallel downloads, a quarter of
it reading labels. The other two follow from its 168 KB per photo downloaded and 101 KB kept. At home the line decides:
2.9 GB take about 8 minutes at 50 Mbit/s. Peak memory is about 1.2 GB, because the 1.1 GB label file is read as a
stream; loaded whole it took 9.4 GB.

What you get, all of it git-ignored:

```
datasets/street/
  raw/                              the label archives, kept so that a second run does not download them again
  train/photos.bin, index.npz       photos and labels, packed
  val/photos.bin, index.npz
```

With `--train N` the photos that show LVIS street objects come first (there are 11,487), because lamps are what is
scarce; the rest is filled with ordinary traffic. The validation photos come from COCO's own validation split, so they
are new to the network even when it starts from published COCO weights.

If the script cannot reach the servers, these are the files it asks for. Put the three archives in
`datasets/street/raw/` by hand and it will skip that part:

- `https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip`
- `https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip`
- `https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip`
- photos one by one: `https://s3.amazonaws.com/images.cocodataset.org/train2017/000000000009.jpg` and so on

## 4. The trap: LVIS is not labelled everywhere

This is the part worth understanding, because ignoring it trains a network that *unlearns* lamps.

Nobody can check 1,200 categories in 100,000 photos. So LVIS asks, for each category, only about some photos, and
writes down which. For a given class a photo is one of three things:

| the photo is | it means | what the loss does |
|---|---|---|
| **positive** | lamps are there and outlined | learn them, and learn that the rest is not a lamp |
| **negative** | somebody looked, there are none | learn that nothing here is a lamp |
| **unknown** | nobody looked | *say nothing about lamps here* |

COCO is simpler: its classes were checked everywhere, so its photos are never unknown.

Suppose you treat unknown as negative. In a photo with three unlabelled lamps the network finds all three, and the
loss answers "wrong, three times". Since unknown photos outnumber the positive ones, the cheapest solution is to never
say lamp. In formulas, the class loss of cell *a* and class *c* in photo *p* is

$$ L = \sum_{a,c} w_{pc}\,\mathrm{BCE}(\hat y_{ac}, y_{ac}), \qquad w_{pc} = \begin{cases}1 & \text{class } c \text{ was checked in } p\\ 0 & \text{otherwise}\end{cases} $$

and the whole trick is $w$. The gradient of an unknown is zero, not negative. LVIS calls this a *federated* dataset.
In the code: `checked` in [`data.py`](../worldswap/data.py), `class_weights` in [`losses.py`](../worldswap/losses.py).
Three details follow from it:

- A class that joins several categories (street lamp = `streetlight` + `lamppost`) counts as checked when one of them
  was. That is a small bet, not a fact: a photo without streetlights could still hide a lamppost.
- LVIS also marks photos where it outlined *some* objects of a crowd and stopped. There the outlined ones teach, and
  the rest is unknown.
- A mosaic joins four photos that were checked for different classes, so each quarter keeps its own $w$.

**Try it.** Look at the photos where lamps are positive, then at some training canvases:

```bash
uv run scripts/show_data.py --whole --class "street lamp" --count 12
uv run scripts/show_data.py --count 12 --out outputs/mosaics.jpg
```

## 5. Check it before training

Five minutes here save a night of training on broken labels.

1. **Count.** The download ends with the number of masks per class. With `--train 12000` it must match the table above.
2. **Look.** In `outputs/data.jpg` the masks must sit on the objects, the names must be right, and thin poles must
   still be there. In mosaics, check that nothing continues across the seams.
3. **Learn eight photos by heart**, two minutes. The loss must collapse and the mask AP on those same photos must
   climb far above what a real run reaches (here: loss 24 to 2.5, AP 0.62). If not, the data or the code is wrong, not
   the learning rate:
   ```bash
   uv run scripts/train.py --config configs/overfit.toml
   ```
4. **Read the first evaluation in MLflow**: the picture `val_labels_above_model_below` shows the labels in one row and
   the network's answer below it.

## 6. The other candidates

| Dataset | Photos | Lamps and poles as single objects | Getting it | Verdict |
|---|---|---|---|---|
| **COCO + LVIS** (the pick) | 26,825 with streets | yes, in the photos LVIS checked | direct download, no account | labels CC BY 4.0; holiday-photo viewpoints |
| **Mapillary Vistas** | 25,000 | yes, in every photo: 139,230 street lights and 320,098 poles as counted by Dataset Ninja | from Mapillary; 21 GB | the best match in content. CC BY-NC-SA 4.0, so not for commercial use. The next step if lamps stay weak |
| **ADE20K** | 25,574 + 2,000 | yes, objects have their own masks | account for the full set | scenes of every kind, indoors too; read its terms first |
| **Cityscapes** | 5,000 finely labelled | no: only people and vehicles are separated | see its download page | clean, but it cannot teach the lamp example |
| **BDD100K** | 10,000 with instances | not stated in its paper | see its download page | seen from a car, day and night; useful for vehicles only |

The honest summary: Vistas matches the *content* better, COCO + LVIS matches the *constraints* better (no account,
labels free to use, small photos). There is no converter for the others in this folder yet.

## 7. Make it match your camera

A car-park camera hangs high and looks down; COCO photos are taken at eye level. That gap is what your own frames
close, and few are enough because the network already knows what a car is.

1. **Film** the places you care about at different hours: morning, noon, rain, night with the lamps on.
2. **Pick 100 to 300 frames** that differ. Two neighbouring frames of a video are one photo, not two.
3. **Outline every object** of the classes you use, with polygons, in any tool that exports COCO JSON (CVAT and Label
   Studio do). Complete frames matter more than many frames: a forgotten lamp teaches "not a lamp".
4. **Split by place or by day, never by frame.** With frames of the same scene on both sides, validation measures memory.
5. **Pack them** in the training format:

   ```python
   import json
   from pathlib import Path
   import cv2, numpy as np
   from worldswap.classes import STREET_NAMES
   from worldswap.data import PackWriter, Photo, encode

   frames = Path("my_frames")                                      # the pictures and labels.json
   labels = json.loads((frames / "labels.json").read_text())
   name = {c["id"]: c["name"] for c in labels["categories"]}       # must be names of STREET
   with PackWriter(Path("../datasets/mine/train"), STREET_NAMES) as pack:
       for i in labels["images"]:
           photo = Photo(i["id"], (i["height"], i["width"]), checked=np.ones(len(STREET_NAMES), bool))
           for a in labels["annotations"]:
               if a["image_id"] == i["id"]:
                   rings = [np.array(p, np.float32).reshape(-1, 2) for p in a["segmentation"]]
                   photo.objects.append((STREET_NAMES.index(name[a["category_id"]]), rings))
           image = cv2.imread(str(frames / i["file_name"]))
           pack.add(photo, encode(image), image.shape[:2])
   ```

   `checked` is all ones because you looked for everything. If you outlined only lamps, set only the lamp to true.
6. **Continue from the street model** instead of starting over:
   ```bash
   uv run scripts/train.py --config configs/street-finetune.toml --set data.train=../datasets/mine/train \
       --set data.val=../datasets/mine/val --set model.init=checkpoints/street-finetune/best.pt \
       --set train.steps=1000 --set train.lr=1e-4 --set train.body_lr=0.3 --set run.name=mine --set run.ckpt_dir=checkpoints/mine
   ```

## 8. Licences and limits

- The **labels** of COCO and of LVIS are CC BY 4.0: use them, name them.
- The **photos** belong to the people who put them on Flickr, each under its own licence, some of them non-commercial.
  COCO asks to follow Flickr's terms. So the script downloads them for you and this repository never contains them.
  The licence of each photo is in the `images` list of the label files.
- People in the photos are real. Do not publish contact sheets carelessly.
- This repository's rule is to train without labels ([`AGENTS.md`](../../AGENTS.md), section 3). A segmenter that knows
  what a street lamp is cannot follow it; it is the one supervised part of the project.

**Sources.** LVIS: Gupta, Dollar, Girshick, [LVIS: a dataset for large vocabulary instance segmentation](https://arxiv.org/abs/1908.03195).
COCO: Lin et al., [Microsoft COCO](https://arxiv.org/abs/1405.0312), and its [terms](https://huggingface.co/datasets/shunk031/MSCOCO).
Vistas: [announcement of version 2.0](https://blog.mapillary.com/update/2021/01/18/vistas-2-dataset.html), licence and counts from
[Dataset Ninja](https://datasetninja.com/mapillary-vistas-dataset). [ADE20K](https://ade20k.csail.mit.edu/).
[Cityscapes](https://www.cityscapes-dataset.com/dataset-overview/). [BDD100K](https://arxiv.org/abs/1805.04687).
