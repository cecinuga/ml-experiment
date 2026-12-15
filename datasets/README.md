# datasets: the data every STWM version reads

Every dataset the repository uses lives here, once, at the root. Each STWM version reads it from its
own folder as `../datasets/...`, so a dataset is downloaded once and every version trains and is
scored on the very same files. Before this folder existed, each version kept a private `data/`
folder, and a second version had to download everything again or link to the first one's.

Only the READMEs are in git. The files themselves are large (the `davis` set of the published run is
about 0.9 GB) and the downloaders in [`../utils/scripts`](../utils/scripts) rebuild them.

## Layout

```
datasets/
  davis/              training and test data of STWM (v0.1, v0.2, ...); see davis/README.md
    train/videos        DAVIS 2017 clips, MJPG .avi                     get_davis.py
    train/paintings     public-domain paintings, with SOURCES.csv       get_paintings.py
    test/videos         clips never used in training                    get_davis.py --exclude
    test/paintings      paintings never used in training                get_paintings.py --exclude
    zip/                the DAVIS zip, only if its server refuses range requests
  sintel/             the video style transfer benchmark (benchmark.py)
    clips/              MPI Sintel clips with ground-truth flow          get_sintel.py
    styles/             style images kept out of davis/                  get_paintings.py --exclude
    zip/                the Sintel zips, only if range requests fail
  bsds/               BSDS500 images and human segmentations (v0.2's grouping.py)
    val/  test/  train/                                                  get_bsds.py
  art/                open-access art by category (semantic STWM v1.0); see art/README.md
    <category>/         images with SOURCES.csv                          get_paintings.py --categories
```

A folder is one dataset as the repository uses it, named after its source of video or images; the
paintings used with those videos sit beside them.

## Filling it

The downloaders write here by default, whatever folder they are run from. Paths given on the command
line (`--out`, `--exclude`) are relative to where they run, like any other path; the guides run them
from a version's folder, hence the `../datasets/...` in the commands:

```bash
cd style-transfer-world-model.v0.1        # or any other version
uv run ../utils/scripts/get_davis.py      # 12 calm DAVIS clips -> datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py  # 600 paintings -> datasets/davis/train/paintings
uv run ../utils/scripts/get_davis.py --count 6 --out ../datasets/davis/test/videos --exclude ../datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py --count 12 --out ../datasets/davis/test/paintings --exclude ../datasets/davis/train/paintings
uv run ../utils/scripts/get_sintel.py     # the benchmark clips -> datasets/sintel/clips
uv run ../utils/scripts/get_bsds.py       # BSDS500 validation images -> datasets/bsds/val
uv run ../utils/scripts/get_paintings.py --categories all   # art in 15 categories -> datasets/art
```

Every option is in v0.1's [usage guide](../style-transfer-world-model.v0.1/docs/usage.md) and
[benchmark guide](../style-transfer-world-model.v0.1/docs/benchmark.md), in v0.2's
[usage guide](../style-transfer-world-model.v0.2/docs/usage.md) for `get_bsds.py`, and in semantic
STWM v1.0's [usage guide](../semantic-style-transfer-world-model.v1.0/docs/usage.md) for the art
categories.

## Moving data from the old `data/` folders

Data downloaded before this folder existed sits in `style-transfer-world-model.v0.1/data` (or a
version's own `data/`). Moving it is enough; nothing has to be downloaded again. From the repository
root:

```bash
mkdir -p datasets/davis
mv style-transfer-world-model.v0.1/data/train style-transfer-world-model.v0.1/data/test datasets/davis/
```

and, only for the folders that exist:

```bash
mv style-transfer-world-model.v0.1/data/davis datasets/davis/zip
mkdir -p datasets/sintel datasets/bsds
mv style-transfer-world-model.v0.1/data/bench/sintel datasets/sintel/clips
mv style-transfer-world-model.v0.1/data/bench/styles datasets/sintel/styles
mv style-transfer-world-model.v0.1/data/sintel datasets/sintel/zip
mv style-transfer-world-model.v0.2/data/bench/bsds/* datasets/bsds/
```

The frame cache (`cache/` in each version) is keyed by file name, not by folder, so the frames
already decoded stay valid after the move.

## Licences

DAVIS is for research use (davischallenge.org). The paintings are public domain (CC0 images from the
Art Institute of Chicago). The art in `art/` is CC0 (Art Institute of Chicago, Cleveland Museum of
Art) or, from Openverse, CC0 or marked public domain by default; each image's licence is in its
folder's SOURCES.csv. MPI Sintel's terms are in the README inside each archive. The Berkeley
Segmentation Dataset (BSDS500) is for research use.
