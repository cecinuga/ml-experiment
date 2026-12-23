"""From label files to batches: nothing lost, nothing shifted, and the same batch for the same step."""

from __future__ import annotations

import json
import zipfile

import cv2
import numpy as np
import pytest
import torch

from get_street_data import choose, read_labels, stream_json
from worldswap.classes import STREET_NAMES
from worldswap.data import PAD, Augment, Pack, PackWriter, Photo, SizeSchedule, TrainBatches, encode, eval_batches

LAMP, CAR, PERSON = (STREET_NAMES.index(n) for n in ("street lamp", "car", "person"))
PLAIN = Augment(mosaic=0., zoom=[1., 1.], flip=0., hue=0., saturation=0., value=0.)


def batches(pack: Pack, **changes) -> TrainBatches:
    options = dict(batch=4, sizes=SizeSchedule([64, 96], [.5, .5], 10), aug=Augment(), seed=3, rare=.1, plain_from=8) | changes
    return TrainBatches(pack, **options)


def same(a, b) -> bool:
    return all(torch.equal(getattr(a, f), getattr(b, f)) for f in a.__dataclass_fields__)


@pytest.mark.parametrize("chunk", [1, 7, 1 << 20])
def test_streamed_json_equals_json_loads(tmp_path, chunk):
    """Every place where a chunk may end: inside a number, a string with braces, an escape, between two items."""
    whole = {"info": {"year": 2017, "note": "a ] } , \" brace"}, "images": [{"id": 12345, "size": [1.5e3, -2]}, {"id": 2}],
             "empty": [], "annotations": [{"id": k, "text": "è \\ {" * k} for k in range(5)], "count": 987654}
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("a.json", json.dumps(whole, indent=1))
    found: dict[str, list] = {"images": [], "annotations": []}
    for key, item in stream_json(tmp_path / "a.zip", "a.json", ("images", "annotations"), chunk):
        found[key].append(item)
    assert found == {k: whole[k] for k in found}


def test_streamed_json_reports_a_cut_file(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("a.json", '{"images": [{"id": 1}, {"id"')
    with pytest.raises(ValueError, match="ends too early"):
        list(stream_json(tmp_path / "a.zip", "a.json", ("images",)))


@pytest.fixture()
def label_files(tmp_path):
    """Two photos in both sources and one only in COCO. LVIS searched photo 1 for lamps, and found one."""
    square = lambda x: [[x, 10, x + 40, 10, x + 40, 90, x, 90]]
    photos = [dict(id=i, height=100, width=200, file_name=f"{i}.jpg") for i in (1, 2, 3)]
    coco = dict(images=photos, categories=[dict(id=3, name="car"), dict(id=99, name="toaster")],
                annotations=[dict(id=1, image_id=1, category_id=3, iscrowd=0, area=3200, bbox=[50, 10, 40, 80], segmentation=square(50)),
                             dict(id=2, image_id=1, category_id=99, iscrowd=0, area=3200, bbox=[50, 10, 40, 80], segmentation=square(50)),
                             dict(id=3, image_id=2, category_id=3, iscrowd=1, area=9, bbox=[0, 0, 100, 50], segmentation=dict(counts=[1], size=[1, 1])),
                             dict(id=4, image_id=2, category_id=3, iscrowd=0, area=3200, bbox=[120, 10, 40, 80], segmentation=square(120))])
    lvis = dict(images=[{**p, "neg_category_ids": [], "not_exhaustive_category_ids": [], "coco_url": "x"} for p in photos[:2]],
                categories=[dict(id=7, name="streetlight"), dict(id=8, name="street_sign")],
                annotations=[dict(id=1, image_id=1, category_id=7, area=3200, bbox=[100, 10, 40, 80], segmentation=square(100))])
    lvis["images"][1]["neg_category_ids"] = [8]
    for archive, member, content in (("annotations_trainval2017.zip", "annotations/instances_val2017.json", coco),
                                     ("lvis_v1_val.json.zip", "lvis_v1_val.json", lvis)):
        with zipfile.ZipFile(tmp_path / archive, "w") as z:
            z.writestr(member, json.dumps(content))
    return tmp_path


def test_labels_of_two_sources_are_joined(label_files):
    photos = read_labels(label_files, "val")
    assert set(photos) == {1, 2}                                        # photo 3 was never labelled by LVIS
    assert sorted(c for c, _ in photos[1].objects) == sorted([CAR, LAMP])
    assert np.allclose(photos[1].objects[0][1][0].min(0), [50, 10])
    assert [i[0] for i in photos[2].ignore] == [CAR]                    # a crowd is neither an object nor background


def test_only_searched_classes_count_as_absent(label_files):
    photos = read_labels(label_files, "val")
    assert photos[1].checked[CAR] and photos[2].checked[CAR]            # COCO searched every photo for its classes
    assert photos[1].checked[LAMP] and not photos[2].checked[LAMP]      # LVIS did not
    assert photos[2].checked[STREET_NAMES.index("sign")] and not photos[1].checked[STREET_NAMES.index("sign")]
    assert {p.id for p in choose(photos, 0, seed=0)} <= {1, 2}


def test_a_pack_gives_back_what_was_written(tmp_path):
    image = np.full((80, 120, 3), (200, 40, 40), np.uint8)
    ring, hole = np.array([[12, 8], [60, 8], [60, 40]], np.float32), np.array([[70, 50], [90, 50], [90, 70]], np.float32)
    checked = np.arange(len(STREET_NAMES)) % 2 == 0
    with PackWriter(tmp_path, STREET_NAMES) as w:
        w.add(Photo(5, (80, 120), checked), encode(image), (80, 120))
        w.add(Photo(9, (160, 240), checked, [(CAR, [2 * ring, 2 * hole]), (LAMP, [2 * ring])], [(PERSON, 0, 0, 240, 80)]), encode(image), (80, 120))
    pack = Pack(tmp_path)
    assert len(pack) == 2 and list(pack.object_classes(0)) == [] and list(pack.object_classes(1)) == [CAR, LAMP]
    points, corners, rings = pack.outlines(1)
    assert np.allclose(points[corners[1]:corners[2]] * (120, 80), hole, atol=1e-4) and rings.tolist() == [0, 2, 3]
    assert np.allclose(pack.ignore_box[0], [0, 0, 1, .5]) and (pack.checked[1] == checked).all()
    assert pack.image(1).shape == (80, 120, 3) and pack.image(1, .5).shape == (40, 60, 3) and pack.image(1, .2).shape == (20, 30, 3)
    assert np.abs(pack.image(1).astype(int) - image).max() < 6
    assert len(Pack(tmp_path, limit=1)) == 1


def test_a_failed_download_leaves_no_pack(tmp_path):
    with pytest.raises(RuntimeError), PackWriter(tmp_path, STREET_NAMES):
        raise RuntimeError("network")
    with pytest.raises(SystemExit, match="get_street_data"):
        Pack(tmp_path)


def test_a_batch_depends_only_on_seed_and_step(toy_pack):
    a, b = batches(toy_pack), batches(toy_pack, threads=3)
    a[0], a[7]                                                          # what came before must not matter
    assert same(a[5], b[5]) and not torch.equal(a[4].images, a[3].images[:, :, :64, :64])
    assert not torch.equal(a[5].images, batches(toy_pack, seed=4)[5].images)


def test_masks_and_boxes_agree(toy_pack):
    """The box of every painted object must be the box of its mask, whatever was cut, moved or mirrored."""
    data, seen = batches(toy_pack, sizes=SizeSchedule([256], [1.], 10)), 0
    for step in (0, 1, 9):
        b = data[step]
        assert b.maps.shape == (4, 64, 64) and b.images.shape == (4, 3, 256, 256) and b.images.dtype == torch.uint8
        for box, photo, slot in zip(b.boxes, b.photo, b.slot):
            ys, xs = np.nonzero(b.maps[photo].numpy() == int(slot))
            if len(ys) < 12:                                            # thin or hidden behind a nearer object
                continue
            mask_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) * 4
            assert (mask_box[:2] >= box[:2].numpy() - 4).all() and (mask_box[2:] <= box[2:].numpy() + 4).all()
            seen += 1
    assert seen > 20


def test_an_object_lands_on_its_pixels(tmp_path):
    """A red square on grey, mirrored and moved: the instance map must cover the red pixels."""
    image = np.full((128, 128, 3), 90, np.uint8)
    image[32:96, 16:64] = (0, 0, 255)
    ring = np.array([[16, 32], [64, 32], [64, 96], [16, 96]], np.float32)
    with PackWriter(tmp_path, STREET_NAMES) as w:
        w.add(Photo(1, (128, 128), np.ones(len(STREET_NAMES), bool), [(CAR, [ring])]), encode(image, 95), (128, 128))
    for flip in (0., 1.):
        aug = Augment(**{**PLAIN.__dict__, "flip": flip, "zoom": [.5, .5]})
        b = batches(Pack(tmp_path), aug=aug, sizes=SizeSchedule([128], [1.], 4), plain_from=0)[1]
        red = (b.images[0, 0].numpy() > 170)[2::4, 2::4]
        assert red.sum() > 40 and (red == (b.maps[0].numpy() == 1)).mean() > .99


def test_a_mosaic_remembers_what_each_photo_was_searched_for(tmp_path):
    with PackWriter(tmp_path, STREET_NAMES) as w:
        for n in range(4):
            w.add(Photo(n, (64, 64), np.arange(len(STREET_NAMES)) == n), encode(np.zeros((64, 64, 3), np.uint8)), (64, 64))
    b = batches(Pack(tmp_path), plain_from=10)[0]
    assert (b.checked.sum(-1) == 1).all()                               # each quadrant kept its own photo's list
    assert ((b.split > .2 * 64) & (b.split < .8 * 64)).all()
    alone = batches(Pack(tmp_path), plain_from=0)[0]
    assert (alone.checked == alone.checked[:, :1]).all()


def test_rare_classes_are_drawn_more_often(tmp_path):
    blank, everything = encode(np.zeros((32, 32, 3), np.uint8)), np.ones(len(STREET_NAMES), bool)
    ring = [np.array([[0, 0], [20, 0], [20, 20]], np.float32)]
    with PackWriter(tmp_path, STREET_NAMES) as w:
        for n in range(100):
            w.add(Photo(n, (32, 32), everything, [(LAMP if n == 0 else CAR, ring)]), blank, (32, 32))
    weights = Pack(tmp_path).draw_weights(floor=.04)
    assert np.isclose(weights.sum(), 1) and np.isclose(weights[0] / weights[1], np.sqrt(.04 / .01))


def test_sizes_grow_by_schedule():
    sizes = SizeSchedule([64, 96, 128], [.5, .25, .25], 100)
    assert [sizes(s) for s in (0, 49, 50, 74, 75, 99)] == [64, 64, 96, 96, 128, 128]
    with pytest.raises(ValueError, match="multiples of 32"):
        SizeSchedule([100], [1.], 10)


def test_every_photo_is_scored_once_and_whole(toy_pack):
    side, count = 160, 0
    for b in eval_batches(toy_pack, side, 5):
        count += len(b.images)
        assert b.images.shape[2] == 128 and b.images.shape[3] == side       # 240 x 320 photos: 120 rows, then grey
        assert (b.images[:, :, 121:] == PAD).all()
    assert count == len(toy_pack)
