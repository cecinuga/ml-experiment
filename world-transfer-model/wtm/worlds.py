"""Drawn worlds: small scenes whose counterpart in any other world is known exactly.

A world-transfer model has no ground truth on photos: nobody can say what *this* street would look like as *that*
village. Here a world is a table (how each purpose is shaped, coloured and sized, the ground, the sky, the usual
light), so the same scene can be drawn again with another table. That counterpart is used to score, never to train.

* A **purpose** (transport, light, ...) is what the worlds share. Its shape, colours, natural size and natural height
  above the ground change from world to world.
* A **scene** is a layout: where objects stand, their purposes, the light. It does not know how things look.
* The input's position, size and light are the invariants. The world pulls each of them toward its own habit, and
  `counterpart` lets them move by a tolerance and not more (see `tolerance.py`).
* **Marks** are small dark spots on the ground that no segmenter reports. They belong to the scene, so a faithful
  transfer keeps them.

Conventions: images are (B, 3, SIZE, SIZE) floats in 0-1, y points down, positions are in pixels, sizes are the
geometric mean of a box's sides in log pixels, light is (log gain R, G, B, direction in -1..1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

SIZE = 64                                   # pixels per side: the latent grid of a 512-pixel photo at 1/8
CROP = 32                                   # side of an entity's cut-out, in its own box
OBJECTS = 4                                 # most objects in a scene
PARTS = 4                                   # primitives per object
PURPOSES = ("transport", "light", "shelter", "seat", "plant", "container")
STUFF = ("ground", "sky")                   # regions, not objects: they fill the picture behind everything
KINDS = len(PURPOSES) + len(STUFF)
EMBED = 16                                  # length of a purpose embedding

# Width and height in pixels at depth 1, before a world changes them.
_BASE = torch.tensor([[18.0, 10.0], [6.0, 20.0], [20.0, 17.0], [13.0, 7.0], [12.0, 17.0], [8.0, 9.0]])
BASE_LOG_SIZE = _BASE.log().mean(1)
BASE_LOG_ASPECT = (_BASE[:, 0] / _BASE[:, 1]).log()

SHADE = 0.35                                # how much the side away from the light darkens
SHADOW = 0.55                               # what is left of the ground's brightness in a cast shadow
MARKS = 6
VARIETY = 3.0                               # how much objects of a kind differ. At 3, two of them overlap about as much
                                            # as two COCO objects do (IoU 0.59 and 0.54, scripts/silhouettes.py)


@dataclass
class Worlds:
    """One row per world. P = objects' purposes, K = purposes and stuff."""
    kind: Tensor                            # (N, P, PARTS) 0 box, 1 ellipse, 2 triangle
    centre: Tensor                          # (N, P, PARTS, 2) in the object's box, -1..1
    half: Tensor                            # (N, P, PARTS, 2)
    colour: Tensor                          # (N, P, PARTS, 3) albedo
    log_size: Tensor                        # (N, P) natural size, relative to the purpose's base size
    log_aspect: Tensor                      # (N, P) log(width / height)
    lift: Tensor                            # (N, P) natural height above the ground, in object sizes
    stuff: Tensor                           # (N, 2, 2, 3) ground and sky, colour at the top and at the bottom
    light: Tensor                           # (N, 4) the usual light
    meaning: Tensor                         # (N, K, EMBED) embedding of "what it is for", as a text encoder sees it

    def __len__(self) -> int:
        return len(self.kind)


@dataclass
class Scenes:
    """A batch of layouts with the world each is drawn in."""
    world: Tensor                           # (B,)
    horizon: Tensor                         # (B,) pixels
    present: Tensor                         # (B, OBJECTS) bool
    purpose: Tensor                         # (B, OBJECTS)
    anchor: Tensor                          # (B, OBJECTS, 2) the point of the ground below the object
    bottom: Tensor                          # (B, OBJECTS, 2) middle of the box's lower side: the object's position
    log_size: Tensor                        # (B, OBJECTS)
    log_aspect: Tensor                      # (B, OBJECTS)
    light: Tensor                           # (B, 4)
    jitter: Tensor                          # (B, OBJECTS, PARTS, 7) what makes two objects of a kind differ
    marks: Tensor                           # (B, MARKS, 4) x, y, radius, brightness

    def __len__(self) -> int:
        return len(self.world)

    def __getitem__(self, index) -> "Scenes":
        return Scenes(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


def depth_scale(y: Tensor) -> Tensor:
    """How large things look when they stand at height y of the picture: things lower down are nearer."""
    return 0.55 + 0.75 * y / SIZE


def _uniform(shape, low, high, g: torch.Generator) -> Tensor:
    return low + (high - low) * torch.rand(shape, generator=g)


def _hsv(h: Tensor, s: Tensor, v: Tensor) -> Tensor:
    """HSV in 0-1 to RGB in 0-1, last dimension added."""
    k = (torch.tensor([5.0, 3.0, 1.0]) + h[..., None] * 6) % 6
    return v[..., None] * (1 - s[..., None] * torch.minimum(k, 4 - k).clamp(0, 1))


def make_worlds(n: int, seed: int) -> Worlds:
    """n random worlds. Within a world, objects share a palette of 4 colours; ground and sky are far from it."""
    g = torch.Generator().manual_seed(seed)
    p = len(PURPOSES)
    kind = torch.randint(0, 3, (n, p, PARTS), generator=g)
    centre = _uniform((n, p, PARTS, 2), -0.75, 0.75, g)
    half = _uniform((n, p, PARTS, 2), 0.2, 0.55, g)
    centre[:, :, 0] *= 0.2                                                  # the first part is the body
    half[:, :, 0] = _uniform((n, p, 2), 0.6, 1.0, g)
    for i, stem in ((PURPOSES.index("light"), 0.35), (PURPOSES.index("plant"), 0.25)):     # a stem and a top
        kind[:, i, 0] = 0
        half[:, i, 0] = torch.stack([_uniform((n,), 0.12, stem, g), torch.ones(n)], -1)
        centre[:, i, 1] = torch.stack([torch.zeros(n), _uniform((n,), -0.75, -0.45, g)], -1)
        half[:, i, 1] = torch.stack([_uniform((n,), 0.7, 1.0, g), _uniform((n,), 0.25, 0.5, g)], -1)
        centre[:, i, 2:, 1] = centre[:, i, 2:, 1] * 0.4 - 0.4

    hue = _uniform((n, 1), 0, 1, g)
    palette = _hsv((hue + _uniform((n, 4), -0.18, 0.18, g)) % 1, _uniform((n, 4), 0.35, 0.95, g),
                   _uniform((n, 4), 0.25, 0.95, g))
    pick = torch.randint(0, 4, (n, p, PARTS), generator=g)
    colour = palette[torch.arange(n)[:, None, None], pick]
    away = (hue + _uniform((n, 2), 0.3, 0.7, g)) % 1                        # opposite side of the colour wheel
    stuff = _hsv(away[..., None] + _uniform((n, 2, 2), -0.04, 0.04, g),
                 _uniform((n, 2, 1), 0.1, 0.5, g).expand(n, 2, 2),
                 _uniform((n, 2, 1), 0.5, 0.9, g) * _uniform((n, 2, 2), 0.85, 1.1, g))

    light = torch.cat([_uniform((n, 1), -0.3, 0.05, g) + _uniform((n, 3), -0.15, 0.15, g),
                       _uniform((n, 1), -1, 1, g)], -1)
    shared = torch.linalg.qr(torch.randn(EMBED, EMBED, generator=torch.Generator().manual_seed(0)))[0][:KINDS]
    look = 0.5 * torch.nn.functional.normalize(torch.randn(n, 1, EMBED, generator=g), dim=-1)
    meaning = shared + look + 0.3 * torch.randn(n, KINDS, EMBED, generator=g) / math.sqrt(EMBED)
    return Worlds(kind, centre, half, colour, _uniform((n, p), -0.35, 0.35, g),
                  BASE_LOG_ASPECT + _uniform((n, p), -0.35, 0.35, g), 0.25 * _uniform((n, p), -1, 1, g).clamp_min(0),
                  stuff.clamp(0, 1), light, meaning)


def draw_layouts(worlds: Worlds, world: Tensor, g: torch.Generator, variety: float = VARIETY) -> Scenes:
    """One random scene per entry of `world`, each with the natural sizes, heights and light of its world."""
    b = len(world)
    horizon = _uniform((b,), 0.3, 0.42, g) * SIZE
    slot = SIZE / OBJECTS
    x = (torch.rand(b, OBJECTS, generator=g).argsort(1) + _uniform((b, OBJECTS), 0.25, 0.75, g)) * slot
    y = horizon[:, None] + 6 + torch.rand(b, OBJECTS, generator=g) * (SIZE - 8 - horizon[:, None])
    y = y.sort(1).values                                                    # far ones first: the painter's order
    purpose = torch.randint(0, len(PURPOSES), (b, OBJECTS), generator=g)
    present = torch.arange(OBJECTS) < torch.randint(2, OBJECTS + 1, (b, 1), generator=g)
    present = present.gather(1, torch.rand(b, OBJECTS, generator=g).argsort(1))
    own = 0.06 * torch.randn(b, OBJECTS, 3, generator=g)                    # every object is a little different
    light = worlds.light[world] + torch.cat([0.08 * torch.randn(b, 3, generator=g),
                                             0.25 * torch.randn(b, 1, generator=g)], -1)
    light[:, 3].clamp_(-1, 1)
    marks = torch.stack([_uniform((b, MARKS), 2, SIZE - 2, g),
                         horizon[:, None] + 3 + torch.rand(b, MARKS, generator=g) * (SIZE - 5 - horizon[:, None]),
                         _uniform((b, MARKS), 0.8, 1.8, g), _uniform((b, MARKS), 0.55, 0.8, g)], -1)
    s = Scenes(world, horizon, present, purpose, torch.stack([x, y], -1), torch.zeros(b, OBJECTS, 2),
               torch.zeros(b, OBJECTS), worlds.log_aspect[world[:, None], purpose] + own[..., 1], light,
               variety * torch.randn(b, OBJECTS, PARTS, 7, generator=g), marks)
    bottom, log_size = natural_geometry(s, worlds)
    log_size = log_size + own[..., 0]
    return replace(s, bottom=bottom, log_size=log_size)


def natural_geometry(s: Scenes, worlds: Worlds) -> tuple[Tensor, Tensor]:
    """Position (B, OBJECTS, 2) and log size (B, OBJECTS) that the scene's world gives to objects on these anchors."""
    w = s.world[:, None]
    log_size = BASE_LOG_SIZE[s.purpose] + worlds.log_size[w, s.purpose] + depth_scale(s.anchor[..., 1]).log()
    rise = worlds.lift[w, s.purpose] * log_size.exp()
    return s.anchor - torch.stack([torch.zeros_like(rise), rise], -1), log_size


def parts_of(worlds: Worlds, world: Tensor, purpose: Tensor, jitter: Tensor) -> tuple[Tensor, ...]:
    """The primitives of individual objects: kind, centre, half (in a box that they fill exactly) and colour."""
    centre = worlds.centre[world, purpose] + 0.07 * jitter[..., 0:2]
    half = worlds.half[world, purpose] * (0.10 * jitter[..., 2:4]).exp()
    low, high = (centre - half).amin(-2, keepdim=True), (centre + half).amax(-2, keepdim=True)
    scale = 2 / (high - low)
    colour = (worlds.colour[world, purpose] + 0.03 * jitter[..., 4:7]).clamp(0, 1)
    return worlds.kind[world, purpose], (centre - (low + high) / 2) * scale, half * scale, colour


def paint(kind: Tensor, centre: Tensor, half: Tensor, colour: Tensor, x: Tensor, y: Tensor,
          half_px: Tensor) -> tuple[Tensor, Tensor]:
    """Draw objects from their parts. Arguments have leading dimensions L; x, y are (*L, H, W) box coordinates
    and half_px (*L, 2) is half the box in pixels. Returns albedo (*L, 3, H, W) and coverage (*L, H, W)."""
    albedo, cover = torch.zeros(*x.shape[:-2], 3, *x.shape[-2:]), torch.zeros_like(x)
    for i in range(kind.shape[-1]):
        c, h = centre[..., i, :, None, None], half[..., i, :, None, None]
        u, v = (x - c[..., 0, :, :]) / h[..., 0, :, :], (y - c[..., 1, :, :]) / h[..., 1, :, :]
        box = torch.maximum(u.abs(), v.abs()) - 1
        ellipse = (u * u + v * v + 1e-6).sqrt() - 1
        triangle = torch.maximum(0.7 * (u.abs() - (v + 1) / 2), v - 1)
        k = kind[..., i, None, None]
        d = torch.where(k == 0, box, torch.where(k == 1, ellipse, triangle))
        a = (0.5 - d * (half[..., i, :] * half_px).amin(-1)[..., None, None]).clamp(0, 1)   # one soft pixel
        albedo = albedo * (1 - a.unsqueeze(-3)) + colour[..., i, :, None, None] * a.unsqueeze(-3)
        cover = cover + a * (1 - cover)
    return albedo / cover.clamp_min(1e-4).unsqueeze(-3), cover


def box_sides(log_size: Tensor, log_aspect: Tensor) -> Tensor:
    """Width and height in pixels, last dimension added."""
    return torch.stack([(log_size + log_aspect / 2).exp(), (log_size - log_aspect / 2).exp()], -1)


def box_coordinates(bottom: Tensor, sides: Tensor, size: int = SIZE) -> tuple[Tensor, Tensor]:
    """Where every pixel is inside each box: x and y, (*L, size, size), -1..1 from side to side, y down."""
    px = torch.arange(size) + 0.5
    x = (px - bottom[..., 0, None]) / (sides[..., 0, None] / 2)
    y = (px - bottom[..., 1, None]) / (sides[..., 1, None] / 2) + 1
    return (x[..., None, :].expand(*x.shape[:-1], size, size), y[..., :, None].expand(*y.shape[:-1], size, size))


def shading(x: Tensor, light: Tensor) -> Tensor:
    """Brightness across an object lit from one side. x: box coordinates (B, ..., H, W); light: (B, 4)."""
    direction = light[:, 3].view(-1, *[1] * (x.dim() - 1))
    return 1 + SHADE * direction * x.clamp(-1, 1)


def stuff_layers(colours: Tensor, horizon: Tensor) -> Tensor:
    """Sky above the horizon and ground below, (B, 3, SIZE, SIZE). colours: (B, 2, 2, 3), as Worlds.stuff."""
    y = (torch.arange(SIZE) + 0.5)[None]
    h = horizon[:, None]
    t = torch.where(y > h, (y - h) / (SIZE - h), y / h)[:, None, :, None]
    ground, sky = (colours[:, i, 0, :, None, None] * (1 - t) + colours[:, i, 1, :, None, None] * t for i in (0, 1))
    below = (y - h + 0.5).clamp(0, 1)[:, None, :, None]
    return (ground * below + sky * (1 - below)).expand(-1, -1, -1, SIZE)


def cast_shadows(s: Scenes, sides: Tensor) -> Tensor:
    """How much of the ground's brightness is left, (B, 1, SIZE, SIZE): an ellipse at each object's anchor."""
    centre = s.anchor + torch.stack([-0.5 * s.light[:, 3:] * sides[..., 0], torch.zeros_like(sides[..., 0])], -1)
    radius = torch.stack([0.6 * sides[..., 0], 0.14 * sides[..., 0] + 1], -1)
    px = torch.arange(SIZE) + 0.5
    u = (px - centre[..., 0, None]) / radius[..., 0, None]
    v = (px - centre[..., 1, None]) / radius[..., 1, None]
    r = (u[..., None, :] ** 2 + v[..., :, None] ** 2 + 1e-6).sqrt()
    dark = ((1 - r) * radius.amin(-1)[..., None, None] + 0.5).clamp(0, 1) * s.present[..., None, None]
    return (1 - (1 - SHADOW) * dark.amax(1, keepdim=True)).where(_below(s.horizon), torch.ones(()))


def _below(horizon: Tensor) -> Tensor:
    return ((torch.arange(SIZE) + 0.5)[None] > horizon[:, None])[:, None, :, None]


def draw_marks(s: Scenes) -> Tensor:
    """Brightness of the ground under the marks, (B, 1, SIZE, SIZE)."""
    px = torch.arange(SIZE) + 0.5
    x, y, radius, keep = s.marks.unbind(-1)
    r = ((px - x[..., None])[..., None, :] ** 2 + (px - y[..., None])[..., :, None] ** 2).sqrt()
    dark = (1 - keep)[..., None, None] * (radius[..., None, None] - r + 0.5).clamp(0, 1)
    return (1 - dark.amax(1, keepdim=True)).where(_below(s.horizon), torch.ones(()))


def render(s: Scenes, worlds: Worlds) -> tuple[Tensor, Tensor]:
    """Draw scenes. Returns images (B, 3, SIZE, SIZE) and what is visible of each object, (B, OBJECTS, SIZE, SIZE)."""
    sides = box_sides(s.log_size, s.log_aspect)
    x, y = box_coordinates(s.bottom, sides)
    albedo, cover = paint(*parts_of(worlds, s.world[:, None], s.purpose, s.jitter), x, y, sides / 2)
    cover = cover * s.present[..., None, None]
    albedo = albedo * shading(x, s.light)[:, :, None]
    image = stuff_layers(worlds.stuff[s.world], s.horizon) * draw_marks(s) * cast_shadows(s, sides)
    visible = torch.zeros_like(cover)
    for i in range(OBJECTS):                                                # far to near
        a = cover[:, i, None]
        image = image * (1 - a) + albedo[:, i] * a
        visible = visible * (1 - a)
        visible[:, i] = cover[:, i]
    return (image * s.light[:, :3, None, None].exp()).clamp(0, 1), visible
