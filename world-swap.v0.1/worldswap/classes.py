"""What the segmenter looks for and what each thing is like: the one table to edit for another taxonomy.

`STREET` lists the trained classes. A class takes its labels from COCO categories, which are labelled in
every COCO photo, or from LVIS categories, which are labelled only in the photos where LVIS checked them
(`data.py` keeps track of which). COCO alone has no street lamp, pole, sign or bin, the very things a car
park is made of; LVIS labels them on the same photos.

A `Role` says what an object does in a scene. The world map (`runtime.world_map`) pairs scene classes with
world concepts by comparing roles, so nothing here mentions what replaces what.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Role:
    """height: usual height in metres. aspect: height / width. moves: by itself. alive: person or animal."""

    height: float
    aspect: float
    moves: bool = False
    alive: bool = False


@dataclass(frozen=True)
class StreetClass:
    """source: "coco" or "lvis", the label set `labels` are categories of."""

    name: str
    role: Role
    source: str
    labels: tuple[str, ...]


def _coco(name: str, *role) -> StreetClass:
    return StreetClass(name, Role(*role), "coco", (name,))


def _lvis(name: str, labels: tuple[str, ...], *role) -> StreetClass:
    return StreetClass(name, Role(*role), "lvis", labels)


STREET: tuple[StreetClass, ...] = (
    _coco("person", 1.7, 2.6, True, True),
    _coco("bicycle", 1.1, 0.7, True),
    _coco("car", 1.5, 0.5, True),
    _coco("motorcycle", 1.2, 0.7, True),
    _coco("bus", 3.2, 0.5, True),
    _coco("train", 4.0, 0.3, True),
    _coco("truck", 3.0, 0.6, True),
    _coco("traffic light", 4.0, 3.0),
    _coco("fire hydrant", 0.8, 1.8),
    _coco("stop sign", 2.5, 3.0),
    _coco("parking meter", 1.4, 3.5),
    _coco("bench", 0.9, 0.55),
    _coco("bird", 0.3, 0.9, True, True),
    _coco("cat", 0.3, 0.8, True, True),
    _coco("dog", 0.6, 0.9, True, True),
    _coco("backpack", 0.5, 1.3),
    _coco("umbrella", 0.6, 0.6),
    _coco("handbag", 0.3, 1.0),
    _coco("suitcase", 0.7, 1.4),
    _coco("skateboard", 0.2, 0.25),
    _coco("chair", 0.9, 1.4),
    _coco("potted plant", 0.8, 1.2),
    _lvis("street lamp", ("streetlight", "lamppost"), 8.0, 6.0),
    _lvis("pole", ("pole", "telephone_pole", "flagpole"), 6.0, 12.0),
    _lvis("sign", ("street_sign", "signboard", "billboard"), 2.5, 2.5),
    _lvis("trash can", ("trash_can",), 1.0, 1.5),
    _lvis("traffic cone", ("cone",), 0.7, 1.6),
    _lvis("mailbox", ("mailbox_(at_home)", "postbox_(public)"), 1.2, 1.8),
    _lvis("barrel", ("barrel",), 0.9, 1.4),
    _lvis("statue", ("statue_(sculpture)",), 2.5, 2.0),
)
STREET_NAMES = tuple(c.name for c in STREET)

# COCO categories that make a photo a street photo, and so worth training on
OUTDOOR = ("bicycle", "car", "motorcycle", "bus", "train", "truck", "traffic light", "fire hydrant", "stop sign",
           "parking meter")

# the 80 COCO classes in the order of the published checkpoints
COCO = tuple(c.replace("_", " ") for c in """
person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench
bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard
sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon
bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table
toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors
teddy_bear hair_drier toothbrush""".split())

# what the reference worlds are made of
CONCEPTS: dict[str, Role] = {
    "tree": Role(8.0, 1.1), "bush": Role(1.2, 0.65), "rock": Role(0.8, 0.6),
    "bear": Role(1.4, 0.7, True, True), "standing bear": Role(1.9, 1.7, True, True), "owl": Role(0.6, 1.7, True, True),
    "acacia": Role(7.0, 0.8), "dry bush": Role(1.2, 0.65), "giraffe": Role(4.5, 1.8, True, True),
    "elephant": Role(3.0, 0.85, True, True), "zebra": Role(1.4, 0.8, True, True),
}
SCENE: dict[str, Role] = {c.name: c.role for c in STREET}


def published_rows(names: tuple[str, ...] = STREET_NAMES) -> dict[int, int]:
    """{our class index: row of the same class in a published COCO checkpoint}."""
    return {i: COCO.index(n) for i, n in enumerate(names) if n in COCO}
