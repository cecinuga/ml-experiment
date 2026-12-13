"""The entity options every v0.2 script shares (stylize, evaluate, benchmark), and their check."""

from __future__ import annotations

import argparse

from .config import EntityCfg


def add_entity_args(p: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """Add the "entities" and "transfer" option groups; returns "transfer" for the script's own options.
    Every option defaults to None, which keeps the model's (or the config's) setting."""
    d = EntityCfg()
    ent = p.add_argument_group("entities", "how the clip and the painting are split; every default comes from the "
                               "[entity] section of the config")
    ent.add_argument("--entities", type=int, metavar="K",
                     help=f"clip entities per window of frames; 1 with --style-entities 1 is v0.1's single map; "
                          f"0 = automatic, at the largest jump in merge cost (default: {d.entities})")
    ent.add_argument("--style-entities", type=int, metavar="K",
                     help=f"painting entities; 0 = automatic (default: {d.style_entities})")
    ent.add_argument("--min-style-cells", type=int, metavar="N",
                     help=f"painting entities smaller than N latent cells merge into their parent "
                          f"(default: {d.min_style_cells})")
    ent.add_argument("--window", type=int, metavar="N",
                     help=f"frames per space-time tree (default: {d.window})")
    ent.add_argument("--overlap", type=int, metavar="N",
                     help=f"frames neighbouring windows share, to link their entities (default: {d.overlap})")
    ent.add_argument("--no-flow-links", dest="flow_links", action="store_const", const=False, default=None,
                     help="build the space-time tree without optical-flow links between frames")
    ent.add_argument("--walk-steps", type=int, metavar="N",
                     help=f"random-walk steps that soften entity edges; 0 = hard edges (default: {d.walk_steps})")
    ent.add_argument("--temporal", type=float, metavar="G",
                     help=f"weight of the previous frame's memberships, carried along the flow; 0 = off "
                          f"(default: {d.temporal})")
    ent.add_argument("--affinity", metavar="PATH",
                     help="neighbour predictor from `train.py affinity`: its errors mark entity boundaries "
                          "(default: none, plain Ward on the latents)")
    ent.add_argument("--affinity-weight", type=float, metavar="B",
                     help=f"how much a hard-to-predict boundary raises the cost of merging across it "
                          f"(default: {d.affinity_weight})")

    tr = p.add_argument_group("transfer")
    tr.add_argument("--cov-blend", type=float, metavar="L",
                    help=f"1 = move each entity's mean only, with the clip's covariance map; 0 = full per-entity "
                         f"maps (more contrast per entity, more flicker); in between, a blend (default: {d.cov_blend})")
    tr.add_argument("--max-gain", type=float, metavar="G",
                    help=f"cap on how much the map may amplify small frame-to-frame changes (largest singular value "
                         f"of the path); 0 = no cap (default: {d.max_gain})")
    tr.add_argument("--position-weight", type=float, metavar="W",
                    help=f"share of the matching cost given to where entities sit in the frame, 0 to 1: sky to the "
                         f"top of the painting (default: {d.position_weight})")
    tr.add_argument("--unbalanced", type=float, metavar="U",
                    help=f"share of each painting entity that may stay unused, 0 to below 1, so small details "
                         f"need not be copied (default: {d.unbalanced})")
    tr.add_argument("--colour-mode", choices=["global", "entity"],
                    help=f"global: one Lab colour map, as v0.1; entity: each entity's colours toward the painting "
                         f"regions it was matched to (default: {d.colour_mode})")
    return tr


KEYS = ("entities", "style_entities", "min_style_cells", "window", "overlap", "flow_links", "walk_steps", "temporal",
        "affinity", "affinity_weight", "cov_blend", "max_gain", "position_weight", "unbalanced", "colour_mode")


def entity_options(a: argparse.Namespace, p: argparse.ArgumentParser) -> dict:
    """The entity options given on the command line (None ones left out), checked; p.error on a bad value."""
    opts = {k: getattr(a, k) for k in KEYS if getattr(a, k, None) is not None}
    checks = [("entities", lambda v: v >= 0, "must be 0 (automatic) or more"),
              ("style_entities", lambda v: v >= 0, "must be 0 (automatic) or more"),
              ("window", lambda v: v >= 1, "must be at least 1"),
              ("overlap", lambda v: v >= 0, "must be 0 or more"),
              ("walk_steps", lambda v: v >= 0, "must be 0 or more"),
              ("temporal", lambda v: 0 <= v < 1, "must be in [0, 1)"),
              ("cov_blend", lambda v: 0 <= v <= 1, "must be in [0, 1]"),
              ("max_gain", lambda v: v == 0 or v >= 1, "must be 0 (no cap) or at least 1"),
              ("position_weight", lambda v: 0 <= v <= 1, "must be in [0, 1]"),
              ("unbalanced", lambda v: 0 <= v < 1, "must be in [0, 1)")]
    for key, ok, msg in checks:
        if key in opts and not ok(opts[key]):
            p.error(f"--{key.replace('_', '-')} {msg}, got {opts[key]}")
    if "window" in opts and "overlap" in opts and opts["overlap"] >= opts["window"]:
        p.error("--overlap must be smaller than --window")
    return opts


def describe(s: EntityCfg) -> str:
    """One line on the entity settings, for logs and captions."""
    if s.entities == 1 and s.style_entities == 1:
        return "one map for the whole clip (v0.1)"
    k = "auto" if s.entities == 0 else s.entities
    ks = "auto" if s.style_entities == 0 else s.style_entities
    maps = "means only" if s.cov_blend >= 1 else "full maps" if s.cov_blend <= 0 else f"cov blend {s.cov_blend:g}"
    extra = [f"max gain {s.max_gain:g}" if s.max_gain > 0 else "", f"position {s.position_weight:g}"
             if s.position_weight > 0 else "", f"unbalanced {s.unbalanced:g}" if s.unbalanced > 0 else "",
             "affinity" if s.affinity else "", f"colour {s.colour_mode}"]
    return f"{k} clip x {ks} painting entities, window {s.window}, {maps}" + "".join(f", {e}" for e in extra if e)
