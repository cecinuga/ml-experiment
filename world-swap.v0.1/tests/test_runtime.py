"""The video part on drawn scenes, where the clean background and the true motion are known."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from worldswap.classes import CONCEPTS, STREET_NAMES
from worldswap.fill import smooth_fill
from worldswap.grow import Foliage, grow_bush, grow_tree
from worldswap.light import light_table, scene_light
from worldswap.postprocess import Instance
from worldswap.runtime import WorldSwap, hole_mask, world_map
from worldswap.sprites import Sprite, choose, load_world, save_world

FOREST = ["bear", "bush", "owl", "rock", "standing bear", "tree"]
H, W = 180, 320


def scene() -> np.ndarray:
    """Asphalt with soft texture, uint8 BGR."""
    rng = np.random.default_rng(0)
    noise = cv2.resize(rng.normal(120, 14, (H // 4, W // 4, 3)), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(noise, 0, 255).astype(np.uint8)


def with_object(background: np.ndarray, x: float, width: int = 30, height: int = 70, foot: int = 150, name: str = "person"):
    """Draws a blue block standing at x; returns the frame and what a perfect segmenter would say."""
    frame, x0 = background.copy(), int(round(x - width / 2))
    frame[foot - height:foot, x0:x0 + width] = (200, 60, 20)
    return frame, Instance(name, .9, (x0, foot - height, x0 + width, foot), np.ones((height, width), bool))


@pytest.fixture(scope="module")
def world() -> list[Sprite]:
    """One plain sprite per concept: a brown block with a soft edge, as tall and wide as the concept."""
    light, sprites = scene_light(scene()), []
    for k, concept in enumerate(FOREST):
        w = max(12, round(120 / CONCEPTS[concept].aspect))
        image = np.dstack([np.full((120, w, 3), (30, 80, 110), np.uint8), np.full((120, w), 255, np.uint8)])
        image[:2, :, 3] = image[:, :1, 3] = image[:, -1:, 3] = 128
        sprites.append(Sprite(k, concept, image, light))
    return sprites


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return 10 * np.log10(255 ** 2 / max(1e-9, np.mean((a.astype(float) - b) ** 2)))


def test_the_example_of_the_task():
    """Car park in a forest: street lamps become trees, and one class always becomes the same thing."""
    plan = world_map(STREET_NAMES, FOREST)
    assert plan["street lamp"] == "tree" and plan["pole"] == "tree" and set(plan) == set(STREET_NAMES)
    assert world_map(STREET_NAMES, FOREST, {"car": "rock"})["car"] == "rock"


def test_without_objects_nothing_changes(world):
    swap, frame = WorldSwap(world, STREET_NAMES), scene()
    for _ in range(3):
        assert np.array_equal(swap(frame, []), frame)


def test_the_input_frame_is_left_alone(world):
    frame, instance = with_object(scene(), 160)
    before = frame.copy()
    WorldSwap(world, STREET_NAMES)(frame, [instance])
    assert np.array_equal(frame, before)


def test_the_old_object_is_gone_and_a_new_one_stands_there(world):
    swap, background = WorldSwap(world, STREET_NAMES), scene()
    for _ in range(4):
        frame, instance = with_object(background, 160)
        out = swap(frame, [instance])
    blue = (out[..., 0].astype(int) - out[..., 2] > 80).sum()
    [track] = swap.objects.tracks
    assert blue == 0 and track.fit.sprite.concept == swap.map["person"]
    assert np.abs(out[:, :40].astype(int) - background[:, :40]).max() == 0          # far from the object: the same bytes


def test_a_walked_away_object_uncovers_the_true_background(world):
    """What was seen once is remembered: after the object crossed the picture, the ground behind it must be exact."""
    swap, background = WorldSwap(world, STREET_NAMES), scene()
    for x in np.linspace(40, 280, 80):
        frame, instance = with_object(background, x)
        out = swap(frame, [instance])
    left = np.s_[60:160, 30:200]
    assert psnr(out[left], background[left]) > 40


def test_a_shaking_box_does_not_shake_the_sprite(world):
    swap, background, rng, feet = WorldSwap(world, STREET_NAMES), scene(), np.random.default_rng(1), []
    for _ in range(60):
        frame, _ = with_object(background, 160)
        x0, y0, x1, y1 = np.array([145, 80, 175, 150]) + rng.integers(-2, 3, 4)
        swap(frame, [Instance("person", .9, (x0, y0, x1, y1), np.ones((y1 - y0, x1 - x0), bool))])
        feet.append(swap.objects.tracks[0].pose[:2].copy())
    steps = np.abs(np.diff(np.array(feet[10:]), axis=0)).mean()
    assert len({t.id for t in swap.objects.tracks}) == 1 and steps < .3             # the boxes moved by 1.6 px per frame


def test_nothing_is_erased_without_being_replaced(world):
    """An object too unsure to be shown must stay in the picture: here a "car" that is a manhole."""
    swap, background = WorldSwap(world, STREET_NAMES), scene()
    for _ in range(5):
        frame, instance = with_object(background, 160)
        instance.score = .3
        assert np.array_equal(swap(frame, [instance]), frame)
    instance.score = .6
    assert not np.array_equal(swap(frame, [instance]), frame)


def test_unsure_classes_are_shown_after_a_few_frames(world):
    """A pole says 0.15 at its best. With its own start score it is replaced from the third time it is seen, and a single
    false alarm never is."""
    swap, (frame, instance) = WorldSwap(world, STREET_NAMES, start_scores={"pole": .12}), with_object(scene(), 160, 8, name="pole")
    instance.score = .15
    changed = [not np.array_equal(swap(frame, [instance] if k != 1 else []), frame) for k in range(6)]
    assert changed == [False, False, False, True, True, True]           # seen in frames 0, 2 and 3
    instance.score = .06                                                # enough to go on, not to start
    swap(frame, [instance])
    assert swap.objects.shown[0].missed == 0
    assert WorldSwap(world, STREET_NAMES).objects.update([instance], H, W) == ([], [])


def test_a_missed_detection_does_not_blink(world):
    swap, background = WorldSwap(world, STREET_NAMES), scene()
    for k in range(20):
        frame, instance = with_object(background, 160)
        out = swap(frame, [] if k in (12, 13) else [instance])
        assert k < 5 or len(swap.objects.tracks) == 1 and (out[100, 160] != frame[100, 160]).any()


def test_objects_at_the_edge_and_tiny_ones_do_not_crash(world):
    swap, background = WorldSwap(world, STREET_NAMES, moving_camera=True, sun=(1., .2, .3), tint=.5), scene()
    for k in range(6):
        frame = background.copy()
        boxes = [(0, 0, 20, H), (W - 9, 100, W, H), (100, H - 4, 160, H), (50, 50, 55, 56), (0, 0, W, H)]
        out = swap(np.roll(frame, k, 1), [Instance("car", .9, b, np.ones((b[3] - b[1], b[2] - b[0]), bool)) for b in boxes])
        assert out.shape == frame.shape and out.dtype == np.uint8


def test_the_hole_covers_the_object_and_little_more():
    hole = hole_mask([(np.ones((40, 20), bool), 100, 60)], H, W)
    assert hole[60:100, 100:120].all() and hole.sum() < 3 * 40 * 20 and not hole[:50].any()
    assert hole_mask([(np.ones((40, 20), bool), -10, H - 20)], H, W).any()         # partly outside the picture


def test_smooth_fill_continues_a_ramp():
    ramp = np.repeat(np.linspace(40, 200, W).astype(np.uint8)[None, :, None], H, 0).repeat(3, 2)
    hole = np.zeros((H, W), bool)
    hole[60:120, 140:180] = True
    broken = ramp.copy()
    broken[hole] = 0
    filled = smooth_fill(broken, hole)
    assert np.array_equal(filled[~hole], ramp[~hole]) and np.abs(filled[hole].astype(int) - ramp[hole]).mean() < 8


def test_relighting_is_neutral_between_equal_lights():
    light = scene_light(scene())
    table = light_table(light, light).reshape(256, -1)
    assert np.abs(table.astype(int) - np.arange(256)[:, None]).max() <= 1
    darker = light_table(light, scene_light(scene() // 2)).reshape(256, -1)
    assert (darker[128].astype(int) < 128).all()


def test_the_choice_prefers_what_covers_the_object(world):
    light = world[0].light
    solid = lambda h, w: np.full((h, w, 4), 255, np.uint8)
    wide, tall = Sprite(0, "bush", solid(40, 120), light), Sprite(1, "bush", solid(120, 40), light)
    assert choose([wide, tall], "bush", np.ones((90, 30), bool), [], 0).sprite is tall
    assert choose([wide, tall], "bush", np.ones((30, 90), bool), [], 0).sprite is wide
    with pytest.raises(ValueError, match="no sprite of 'tree'"):
        choose([wide], "tree", np.ones((30, 90), bool), [], 0)


def test_a_world_survives_the_disk(world, tmp_path):
    save_world(world, tmp_path / "w.npz")
    again = load_world(tmp_path / "w.npz")
    assert [s.concept for s in again] == [s.concept for s in world]
    assert all(np.array_equal(a.image, b.image) for a, b in zip(again, world)) and np.array_equal(again[0].light, world[0].light)
    with pytest.raises(SystemExit, match="build_world"):
        load_world(tmp_path / "none.npz")


def test_grown_plants_stand_on_the_ground_and_repeat():
    photo = np.random.default_rng(0).integers(0, 255, (120, 120, 3), np.uint8)
    photo[..., 1] |= 128
    foliage = lambda: Foliage(photo, np.ones((120, 120), bool), count=20)
    bark = np.full((64, 32, 3), 70, np.uint8)
    a, b = (grow_tree(foliage(), bark, seed=2, height=200, width=220) for _ in range(2))
    assert np.array_equal(a, b) and a.shape[2] == 4 and 0 <= a[..., 3].min() and a[..., 3].max() <= 1
    crown, trunk = a[:len(a) // 2, :, 3], a[-10:, :, 3]
    assert (crown > .5).any(0).sum() > 3 * (trunk > .5).any(0).sum() > 0
    assert (grow_bush(foliage(), seed=1, height=100, width=130, leaves=80)[..., 3] > .5).mean() > .1
