"""From photos to entities, and through the whole transfer."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from wtm.data import load_photos
from wtm.entities import continued, read_lines, read_scene
from wtm.pipeline import Options, match, paste, redraw
from wtm.store import References, albedo


def test_entities_are_what_was_drawn(photos, dataset, cfg):
    e, cut = photos.scene(0)
    assert sorted(e.names) == ["car", "car", "person", "road", "sky"]
    assert e.region.tolist() == [n in ("road", "sky") for n in e.names]
    assert (e.crop[:, 3].float().mean((1, 2)) > 38).all()
    assert e.label.tolist() == [1, 2, 3, 4, 5] and torch.equal(photos.labels[0], torch.from_numpy(cut.labels))
    assert not e.region[:3].any() and e.region[3:].all()                             # objects have the lowest numbers
    person = e.names.index("person")
    inside = e.crop[person, :3][:, e.crop[person, 3] > 250].float().mean(1)
    assert torch.allclose(inside, torch.tensor([240.0, 200.0, 60.0]), atol=12)      # RGB, not BGR
    again = read_scene(dataset / "train", read_lines(dataset / "train")[0], cfg.data)
    assert np.array_equal(again.labels, cut.labels)


def test_a_region_goes_on_behind_what_hides_it():
    """Stripes with a hole: the hole gets stripes, and nothing that was known changes."""
    stripes = np.zeros((64, 64, 3), np.uint8)
    stripes[:, ::8], stripes[:, 1::8] = 200, 200
    known = np.ones((64, 64), bool)
    known[20:40, 10:50] = False
    out = continued(np.where(known[..., None], stripes, 77), known)
    assert np.array_equal(out[known], stripes[known]) and set(np.unique(out)) <= {0, 200}
    assert 0.15 < (out[20:40, 10:50] > 0).mean() < 0.35
    thin = np.zeros((64, 64), bool)
    thin[:, 5] = True
    assert (continued(np.full((64, 64, 3), 9, np.uint8), thin) == 9).all()


def test_a_small_object_is_not_an_entity_of_its_own(dataset, cfg):
    line = read_lines(dataset / "train")[0]
    assert "person" not in read_scene(dataset / "train", line, replace(cfg.data, min_side=0.31)).names


def test_the_cache_is_read_back_as_it_was_written(cfg, photos):
    again = load_photos(cfg.data, "train", 12, pretrained=False)
    assert torch.equal(again.latent, photos.latent) and torch.equal(again.entities.look, photos.entities.look)
    fewer = load_photos(cfg.data, "train", 2, pretrained=False)
    assert len(fewer.world) == 4 and torch.equal(torch.bincount(fewer.world), torch.tensor([2, 2]))


def test_a_scene_rebuilt_from_its_own_entities_is_the_scene(photos):
    e, cut = photos.scene(3)
    from wtm.compose import Placement

    own = References(albedo(e.crop, e.light, e.region), e.pose)
    home = Placement(e.frame, torch.zeros(len(e), dtype=torch.bool), torch.zeros(len(e)))
    truth = torch.from_numpy(cut.image).permute(2, 0, 1) / 255
    assert (paste(e, cut.labels, own, home) - truth).abs().mean() < 0.03


@pytest.fixture
def city_photo(val_photos):
    return val_photos.scene(val_photos.world.tolist().index(val_photos.worlds.index("city")))


def test_a_scene_goes_to_another_world(net, autoencoder, worlds, city_photo):
    e, cut = city_photo
    choice = match(net.purpose(e), e.region, worlds["beach"], Options())
    got = [worlds["beach"].names[c] for c in choice.chosen.tolist()]
    assert set(got) <= {"boat", "person", "sand", "sky"}
    assert [n in ("sand", "sky") for n in got] == e.region.tolist()             # objects for objects, regions for regions
    new = worlds["beach"].pick(choice.chosen)
    for recompose in ("pixels", "latent"):
        d = redraw(net, autoencoder, e, cut.labels, new, recompose=recompose)
        assert d.picture.shape == (3, 128, 128) and d.shapes.shape == (len(e), 128, 128)
        assert d.picture.isfinite().all() and 0 <= d.picture.min() and d.picture.max() <= 1
    with pytest.raises(ValueError, match="recompose"):
        redraw(net, autoencoder, e, cut.labels, new, recompose="both")


def test_a_perfect_decoder_and_no_light_give_the_pasted_picture(net, autoencoder, worlds, city_photo):
    """The untrained network changes nothing. Where 4 x 4 pixels have one colour, all the rest of the way is exact."""
    e, cut = city_photo
    e = replace(e, light=torch.zeros_like(e.light))
    new = worlds["beach"].pick(match(net.purpose(e), e.region, worlds["beach"], Options()).chosen)
    new.value[:, :3] = torch.tensor([40, 120, 200])[None, :, None, None].byte()
    d = redraw(net, autoencoder, e, cut.labels, new)
    assert torch.allclose(d.picture, paste(e, cut.labels, new, d.placement), atol=2e-3)


def test_a_region_reaches_beyond_its_frame(net, autoencoder, worlds, city_photo):
    """What belongs to no entity goes to the nearest region, however far it is. It used to stay black there."""
    e, cut = city_photo
    e, labels = replace(e, light=torch.zeros_like(e.light), frame=e.frame.clone()), np.zeros_like(cut.labels)
    first, second = (e.region.nonzero()[:, 0] + 1).tolist()
    labels[40:64, 88:], labels[64:88, 88:] = first, second                      # two small regions, and nothing around them
    e.frame[e.region] = torch.tensor([[108, 52, 20, 12], [108, 76, 20, 12]]) / 128
    new = worlds["beach"].pick(match(net.purpose(e), e.region, worlds["beach"], Options()).chosen)
    new.value[:, :3] = torch.tensor([40, 120, 200])[None, :, None, None].byte()
    for recompose in ("pixels", "latent"):
        d = redraw(net, autoencoder, e, labels, new, recompose=recompose)
        assert torch.allclose(d.picture[:, :, :32], paste(e, labels, new, d.placement)[:, :, :32], atol=2e-3)


def test_the_pixels_of_the_input_never_reach_the_output(net, autoencoder, worlds, city_photo):
    """The document's promise: the input's colours and shapes can't be copied, because nothing gets them."""
    e, cut = city_photo
    new = worlds["beach"].pick(match(net.purpose(e), e.region, worlds["beach"], Options()).chosen)
    before = redraw(net, autoencoder, e, cut.labels, new).picture
    noise = torch.randint(0, 256, e.crop.shape, dtype=torch.uint8)
    blind = replace(e, crop=noise, look=torch.rand_like(e.look), names=["?"] * len(e))
    assert torch.equal(redraw(net, autoencoder, blind, cut.labels, new).picture, before)


def test_a_world_without_objects_says_so(net, worlds, city_photo):
    e, _ = city_photo
    beach = worlds["beach"]
    with pytest.raises(ValueError, match="has no entity"):
        match(net.purpose(e), e.region, beach, Options(banned=(~beach.region).nonzero()[:, 0].tolist()))
