# davis: STWM's training and test data

The clips and paintings STWM trains on and is evaluated on, shared by every version. It was
`style-transfer-world-model.v0.1/data` until it moved here.

```
train/videos      DAVIS 2017 clips (480p, MJPG .avi, one JPEG per frame)    data.video_dirs
train/paintings   public-domain paintings, with SOURCES.csv                  data.painting_dirs
test/videos       clips that training never sees                             data.test_video_dirs
test/paintings    paintings that training never sees                         data.test_painting_dirs
zip/              the DAVIS zip, only if its server refuses range requests
```

`train.py` holds out the last 2 training videos and 10% of the training paintings for validation;
only `evaluate.py` reads `test/`. The right-hand column is the config key that points at each
folder (`configs/stwm.toml` of each version).

The published v0.1 run used 60 training clips (the 12 calm ones first, then A to Z) and 600
paintings, then a test set of 6 clips and 12 paintings with the training material excluded. To
rebuild it, from a version's folder:

```bash
uv run ../utils/scripts/get_davis.py --count 60
uv run ../utils/scripts/get_paintings.py --count 600
uv run ../utils/scripts/get_davis.py --count 6 --out ../datasets/davis/test/videos --exclude ../datasets/davis/train/videos
uv run ../utils/scripts/get_paintings.py --count 12 --out ../datasets/davis/test/paintings --exclude ../datasets/davis/train/paintings
```

The clips are fixed; the paintings come from a live museum API, so a later download can return a
slightly different set. DAVIS (Pont-Tuset et al.) is for research use; the paintings are CC0.
