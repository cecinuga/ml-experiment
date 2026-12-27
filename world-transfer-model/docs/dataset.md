# The photo dataset

The two models were trained and scored on drawn worlds. This page is about the step after that: real photos, sorted by
world, with every object cut out and named. One script builds them,
[`scripts/get_dataset.py`](../scripts/get_dataset.py). Training does not read this dataset yet.

```bash
uv run scripts/get_dataset.py                               # fills dataset/train, dataset/val and dataset/test
uv run scripts/get_dataset.py                               # again: checks them, and downloads only what is missing
uv run scripts/get_dataset.py --sheet outputs/dataset.jpg   # look at it: random photos of each world, objects tinted
```

## What the task asks of a dataset

| The [draft](architecture-draft.md) says | So the data must have |
|---|---|
| a world is a homogeneous set of entities | photos sorted by world, not a mix of everything |
| an entity has colours, a shape and a purpose | the mask of every object, and a name to look its purpose up with |
| position, size and light stay | whole scenes, with the objects where they were |
| scenes can be redrawn entity by entity, or all at once | the objects one by one, **and** the regions around them (sky, road, sand) |

Pairs, the same scene in two worlds, are not on the list. They don't exist, and both models learn without them.

## Where it comes from

No public dataset is sorted by world, so the script sorts one. **COCO 2017** has 123,287 photos with five captions each
and *panoptic* labels: every pixel belongs to an object or to a region. **LVIS** labels the same photos with 1,203 finer
names, and adds what COCO has no word for: street lamps, awnings, logs, street signs.

**Which world is this?** A photo joins a world when its captions and its pixels agree. "Beach" needs three of the five
captions to say beach, shore, ocean, surf or wave, and sand or water on 30% of the photo. Neither is enough alone: a
caption can mention a beach towel in a kitchen, and a road through the fields is not a city. A photo
that fits two worlds joins neither. The rules are in [`configs/worlds.toml`](../configs/worlds.toml), one table each.

**What is an object?** COCO's objects are taken as they are. An LVIS object joins if at least 70% of it lies outside
every object already there. Otherwise it is the same thing under another name, or a part: a wheel, a hat, a door handle.
This is the simplest answer to the draft's question about hierarchies (is a car park one entity, or are the cars?), and
the threshold is `FREE` in the script.

**What is left out?** Portraits (one object covers more than half of the photo), photos with fewer than two objects, and
black and white photos, about 3.5%: they can't show the colours of a world.

## What you get

| | train | val | test |
|---|---:|---:|---:|
| city | 932 | 91 | 182 |
| beach | 967 | 95 | 153 |
| farm | 962 | 99 | 51 |
| forest | 573 | 97 | 36 |
| savanna | 982 | 100 | 104 |
| railway | 972 | 97 | 58 |
| harbour, *unseen* | 0 | 0 | 48 |
| snow, *unseen* | 0 | 0 | 127 |
| **photos** | **5,388** | **579** | **759** |
| **objects** | 41,579 | 4,333 | 6,208 |

These are the defaults: at most 1,000 training photos per world, so that the city does not drown the forest.
`--train -1` takes everything; 18,679 photos of COCO fit one of the worlds.

```
dataset/
  raw/                        the label archives, 2.4 GB; delete them once you are sure of the options
  chosen.json                 the options of the last run, and the photos they chose for each folder
  colourless.txt              the photos that turned out black and white
  train/
    scenes.jsonl              one line per photo
    beach/000000001234.jpg    the photo, long side 512 pixels
    beach/000000001234.png    its map: 0 is unlabelled, n is entity n of its line
    city/ farm/ forest/ ...
  val/  test/                 the same
  spare/                      photos that earlier options chose and the last ones did not
```

A line of `scenes.jsonl` has `image`, `mask`, `world`, `width`, `height`, the five `captions` (ready-made text prompts),
the `licence` and `source` of the photo, and its `entities`: `id`, `name`, `kind` (`object`, `region`, or `crowd` for
people too dense to separate), `from` (`coco` or `lvis`), `box` (x, y, width, height) and `pixels`. To cut the largest
object out of a photo:

```python
import json
from pathlib import Path

import cv2
import numpy as np

folder = Path("dataset/train")
scene = json.loads((folder / "scenes.jsonl").open(encoding="utf-8").readline())
photo, labels = cv2.imread(str(folder / scene["image"])), cv2.imread(str(folder / scene["mask"]), cv2.IMREAD_UNCHANGED)
entity = max((e for e in scene["entities"] if e["kind"] == "object"), key=lambda e: e["pixels"])
x, y, w, h = entity["box"]
alpha = np.where(labels == entity["id"], 255, 0).astype(np.uint8)
cv2.imwrite(f"{entity['name']}.png", np.dstack([photo, alpha])[y:y + h, x:x + w])      # transparent around it
```

## Stop it, run it again

The script does not remember how far it got. It looks. Every run compares two things, what the options ask for and what
is on the disk, and does only the difference. A stopped run, a deleted photo and a wish for more photos are then the
same case, and there is no separate "resume" that could go wrong. `--check` prints the comparison and stops there:

```
dataset holds:
  labels  4 of 4 archives
  train   5388 photos, maps to draw
  val     579 photos, maps to draw
  test    337 photos, 429 to download
```

The work has three steps, and each leaves a file that says it is done:

1. **Choose.** Read the labels and pick the photos of each folder. The names go into `chosen.json`, so the next run
   knows what is missing without reading a gigabyte of labels again.
2. **Download** every chosen photo that is not there.
3. **Draw the maps** of the folders that are not complete, from the labels. `scenes.jsonl` is written last, so a folder
   that has one can be used. Only this step starts again from its beginning: two minutes on 4 cores, and no download.

Looking at the disk only works if the disk does not lie. A run that is killed while it writes leaves half a photo, and
image libraries open half a photo without an error: the rest is grey. Hence three habits:

- **A name is a promise.** Every file is written as `name.part` and renamed when it is whole. Renaming is one step for
  the disk, so a file has its final name either complete or not at all.
- **Half an archive is worth keeping.** The labels are four files of up to 861 MB. The next run looks at the size of the
  `.part` and asks the server for the bytes after it (an HTTP `Range` request). If the file on the server is newer than
  the piece, the piece is dropped, since two halves of different files make a broken one.
- **What leaves no trace is written down.** A black and white photo is downloaded, looked at and not kept. Without
  `colourless.txt` it would look missing for ever.

The check of a stored picture reads its last bytes: every JPEG and PNG ends with a fixed mark, and one that was cut off
has lost it. It does not notice a byte that changed in the middle.

**Other options on the same folder.** An option that is left out keeps the value of the last run. `--train 2000` adds
photos, and downloads only the new ones. `--train 100` moves the others to `spare/`, where a later run finds them. Only
`--side` needs another `--out`, because a stored photo can't get its pixels back. New options read the labels again, so
without `raw/` they download 1.5 GB of archives first. The same options don't.

## Why the split looks like this

A test score is only worth something if the network could not have remembered the answer. There are three ways to cheat
without noticing:

1. **The same photo on both sides.** Every photo is in one folder only.
2. **A pretrained part that knows the photo.** Encoders and segmenters are often trained on COCO's training split. So
   the test photos all come from COCO's *validation* split. This is why the test folder is small, 36 forests for
   example.
3. **A world the network has met.** The promise is that a new world needs a new bank and no training. Only worlds that
   are absent from training can test it, so harbour and snow are in the test folder alone.

Tune on `val`. Read `test` once, at the end.

## Checked

On the dataset built with the defaults:

- **Leaks.** No near-identical photos between train, val and test. A 256-bit fingerprint of every photo, and of its
  mirror image, was compared with all the others. The closest pairs differ in 26 bits or more, and by eye they are
  different photos with the same composition (a sunset over the sea).
- **Black and white.** Of the 242 photos left out, 229 have three identical channels. The others are nearly grey.
- **Purposes.** 379 different names. 99.8% of the entities have a word vector in Numberbatch under their whole name, and
  the others word by word ("brick wall").
- **Files.** In 300 random scenes, photo, map and listed pixel counts agree.
- **Cost.** About 5 minutes on 4 cores with a data-centre connection, a bit more than 3 of them after the labels have
  arrived. 1.5 GB of labels and 1.4 GB of photos downloaded, 0.5 GB kept in the three folders, 0.8 GB of peak memory.
- **Stop and go.** A real run was killed or stopped with Ctrl-C in the archives, in the photos and in the maps, and
  started again each time. All 13,455 files came out identical to those of a run in one go. A run on the complete
  dataset, which checks every picture, takes 1.6 seconds.

## Limits

- **These are modern worlds.** COCO has no medieval village. In the whole dataset there are three horse buggies and
  seven wagons, so "car becomes carriage" can't be learned or tested here. That world needs its own photos, as a bank.
- **The forest is thin**, 706 photos, and some of it is a park. The savanna includes zoos.
- **The masks are human labels.** They stand in for a segmenter. The model's target is still the photo itself, but this
  repository's rule is to train without labels ([`AGENTS.md`](../../AGENTS.md), section 3), so results on this dataset
  must say that the masks were given. In use they come from a segmenter, with its errors.
- **LVIS is not complete.** It names many street lamps, not all. A missing lamp stays part of the building behind it.
- **There is no light label.** The direction and colour of the light have to be estimated.

## Add a world

Add a table to `configs/worlds.toml`, build it into another folder, and look at it before training on it:

```bash
uv run scripts/get_dataset.py --train 50 --val 0 --test 0 --out dataset-try --raw dataset/raw
uv run scripts/get_dataset.py --out dataset-try --sheet outputs/try.jpg
```

Specific words beat many captions. "Tree" brought apples and gardens into the forest. "Woods" and "trail" in a single
caption, with trees on 40% of the photo, brought forests.

## Licences

The labels of COCO and LVIS are CC BY 4.0. The photos belong to people on Flickr, each under its own licence, some of
them non-commercial; the licence of each is in its line of `scenes.jsonl`. That is why the script downloads them and
this repository never contains them. The people in them are real: do not publish sheets carelessly.

**Sources.** COCO: Lin et al., [arXiv:1405.0312](https://arxiv.org/abs/1405.0312). Panoptic labels: Kirillov et al.,
[arXiv:1801.00868](https://arxiv.org/abs/1801.00868). LVIS: Gupta et al., [arXiv:1908.03195](https://arxiv.org/abs/1908.03195).
