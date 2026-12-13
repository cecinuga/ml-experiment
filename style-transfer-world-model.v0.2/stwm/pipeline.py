"""STWM v0.2 end to end: the same encoder and decoder as v0.1, with the style moved entity by entity.

    frames ──E──> z_t ──space-time tree, cut──> clip entities ─┐
    style  ──E──> z_s ──tree, cut──────────────> painting entities ─┴─ mixture transport (one map per clip entity)
    z_t ──sum_k w_k(x) T_k──> z'_t ──D (causal)──> frames' ──colour finish (global or per entity)──> output

Two passes over the video, as in v0.1. Pass 1 encodes every frame, accumulates the clip's latent
statistics, and builds one Ward tree per window of frames (cells linked across frames along the
optical flow), cut into entities that keep their identity from window to window; each entity's
statistics are accumulated over the whole clip. The painting gets its own tree. Mixture transport
(mixture.py) then fits one affine map per clip entity, once for the clip. Pass 2 softens each
frame's entity labels into memberships (random walk, then a short average along the flow), moves
every cell by the blend of its entities' maps, and decodes.

With one entity on each side every step reduces to v0.1's single clip-level map, bit for bit. The
latents of pass 1 are kept (float16) when they fit in `cache_mb`, as in v0.1.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch

from stwm_utils.colour import mkl_colour_uint8
from stwm_utils.data import crop_to_multiple, to_tensor, to_uint8
from stwm_utils.decoder import CausalDecoder
from stwm_utils.encoders import Encoder, LatentStats, build_encoder
from stwm_utils.flow import dis_flow
from stwm_utils.transfer import StreamingGaussian

from .config import EntityCfg
from .entity_colour import entity_colour_uint8, style_entity_means
from .memberships import feature_distances, smooth_in_time, walk
from .mixture import SideStats, fit_transport, gains, move, single_map
from .tree import (block_flow, border_cells, build_tree, cut, link, pad_border, stability, window_edges,
                   windows)

log = logging.getLogger(__name__)

CHUNK = 2           # frames per encoder batch
CACHE_MB = 1024     # largest float16 latent cache that skips the second encoding pass


def latent_cache_mb(n_frames: int, height: int, width: int, channels: int, stride: int) -> float:
    """MB needed to keep a clip's latents in float16."""
    return n_frames * channels * (height // stride) * (width // stride) * 2 / 2**20


def standardise(Z: torch.Tensor) -> np.ndarray:
    """Latents (t, C, h, w) -> cells (t*h*w, C), each channel standardised over the window (frame-major order)."""
    X = Z.permute(0, 2, 3, 1).reshape(-1, Z.shape[1]).double()
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X.numpy()


@dataclass
class StylizeResult:
    frames: np.ndarray                  # (T, H, W, 3) uint8, the output
    decoded: np.ndarray                 # before the colour finish
    alpha: float
    colour: float
    w2_latent: float                    # W2 between the whole clip and the whole painting (v0.1's distance)
    labels: np.ndarray                  # (T, h, w) clip entity of every latent cell
    style_labels: np.ndarray            # (hs, ws) painting entity of every latent cell of the style image
    info: dict = field(default_factory=dict)


class STWM:
    """STWM v0.2 at inference: the frozen encoder, its latent statistics, the trained decoder, the entity settings."""

    def __init__(self, encoder: Encoder, stats: LatentStats, decoder: CausalDecoder, device: str = "cpu",
                 entity: EntityCfg | None = None):
        self.E, self.stats, self.D = encoder.to(device).eval(), stats.to(device), decoder.to(device).eval()
        self.device = device
        self.stride = encoder.info.stride
        self.entity = entity or EntityCfg()
        self._predictors: dict[str, object] = {}

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu", entity: EntityCfg | None = None) -> "STWM":
        """Rebuild the model from a checkpoint of the decoder stage (v0.1 and v0.2 checkpoints are the same)."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        enc = build_encoder(**ck["encoder_spec"])
        stats = LatentStats.from_state(enc.info.channels, ck["stats"])
        dec = CausalDecoder(enc.info.channels, **ck["decoder_args"])
        dec.load_state_dict(ck["decoder"])
        return cls(enc, stats, dec, device, entity)

    def settings(self, **options) -> EntityCfg:
        """The model's entity settings with `options` (EntityCfg field names) on top."""
        known = {f.name for f in fields(EntityCfg)}
        bad = set(options) - known
        if bad:
            raise TypeError(f"unknown entity option(s): {', '.join(sorted(bad))}")
        return replace(self.entity, **{k: v for k, v in options.items() if v is not None})

    def predictor(self, path: str):
        """The neighbour predictor at `path` (loaded once), or None for an empty path."""
        if not path:
            return None
        if path not in self._predictors:
            from .affinity import load_predictor

            P, ck = load_predictor(path, self.device)
            if P.channels != self.E.info.channels:
                raise ValueError(f"{path}: predictor for {P.channels} channels, encoder has {self.E.info.channels}")
            if not torch.allclose(LatentStats.from_state(P.channels, ck["stats"]).mean.cpu(), self.stats.mean.cpu()):
                log.warning("%s was trained on other latent statistics than this decoder's: its errors may be off", path)
            self._predictors[path] = P
        return self._predictors[path]

    @torch.no_grad()
    def encode(self, x: torch.Tensor, chunk: int = CHUNK) -> torch.Tensor:
        """(T, 3, H, W) in [0, 1] -> standardised latents (T, C, H/8, W/8)."""
        out = [self.stats.norm(self.E(x[i:i + chunk].to(self.device))) for i in range(0, x.shape[0], chunk)]
        return torch.cat(out)

    def edge_strength(self, z: torch.Tensor, P) -> np.ndarray:
        """One frame's latents (C, h, w) -> a value per grid edge that is high across boundaries: the predictor's
        error with an affinity predictor, the squared latent difference without one."""
        if P is not None:
            return P.edge_errors(z.to(self.device)).astype(np.float64)
        return feature_distances(z.double().numpy())

    # ------------------------------------------------------------------------------------------ trees

    def tree_labels(self, Z: torch.Tensor, disp: list[np.ndarray] | None, k: int, min_size: int,
                    s: EntityCfg, P) -> np.ndarray:
        """Entities of a window of latents Z (t, C, h, w): Ward tree (flow links from disp), cut -> (t, h, w).
        The outer ring of cells (s.border) is left out of the tree and takes its inner neighbours' entities."""
        b = border_cells(Z.shape[-2], Z.shape[-1], s.border)
        if b:
            Z = Z[..., b:-b, b:-b]
            disp = [d[b:-b, b:-b] for d in disp] if disp is not None else None
        t, _, h, w = Z.shape
        edges = window_edges(t, h, w, disp)
        strength = None
        if P is not None and s.affinity_weight != 0:
            spatial = np.concatenate([self.edge_strength(Z[i], P) for i in range(t)])
            links = np.full(len(edges) - len(spatial), np.median(spatial))
            strength = np.concatenate([spatial, links])
        tree = build_tree(standardise(Z), edges, s.fine_regions, strength, s.affinity_weight)
        return pad_border(cut(tree, k, min_size, k_max=s.max_auto).reshape(t, h, w), b)

    @torch.no_grad()
    def style_entities(self, style: np.ndarray, s: EntityCfg, chunk: int = CHUNK):
        """The painting's latent statistics, its entities and their statistics:
        (StreamingGaussian of every cell, labels (hs, ws), SideStats)."""
        z = self.encode(to_tensor(crop_to_multiple(style[None], self.stride)), chunk).cpu()
        acc = StreamingGaussian(z.shape[1])
        acc.add(z)
        if s.style_entities == 1:
            labels = np.zeros(z.shape[-2:], np.int64)
        else:
            labels = self.tree_labels(z, None, s.style_entities, s.min_style_cells, s, self.predictor(s.affinity))[0]
        side = SideStats(z.shape[1])
        side.add(z[0], labels)
        return acc, labels, side

    # ------------------------------------------------------------------------------------------ stylize

    @torch.no_grad()
    def stylize(self, frames: np.ndarray, style: np.ndarray, alpha: float = 0.6, colour: float | None = None,
                eps: float = 1e-3, chunk: int = CHUNK, cache_mb: float = CACHE_MB, **options) -> StylizeResult:
        """frames: (T, H, W, 3) uint8; style: (h, w, 3) uint8. colour=None uses alpha for the colour finish.

        options: entity settings (EntityCfg field names: entities, style_entities, window, cov_blend, max_gain,
        colour_mode, ...), on top of the model's own; None leaves a setting as it is.
        """
        s = self.settings(**options)
        colour = alpha if colour is None else colour
        timing = dict.fromkeys(["encode", "flow", "tree", "stats", "transport_decode", "colour"], 0.0)
        frames = crop_to_multiple(frames, self.stride)
        T, H, W = frames.shape[:3]
        C, h, w = self.E.info.channels, H // self.stride, W // self.stride
        single = s.entities == 1 and s.style_entities == 1
        P = None if single else self.predictor(s.affinity)

        fwd: dict[int, np.ndarray] = {}   # frame t -> cell displacement t -> t + 1
        bwd: dict[int, np.ndarray] = {}   # frame t -> cell displacement t -> t - 1

        def flow(a: int, b: int) -> np.ndarray:
            t0 = time.perf_counter()
            d = block_flow(dis_flow(frames[a], frames[b]), self.stride)
            timing["flow"] += time.perf_counter() - t0
            return d

        # ---------------- pass 1: encode, clip statistics, space-time trees, entity statistics
        need = latent_cache_mb(T, H, W, C, self.stride)
        cache = [] if need <= cache_mb else None
        root = StreamingGaussian(C)
        labels = np.zeros((T, h, w), np.int64)
        content = SideStats(C)
        wins = [] if single else windows(T, s.window, s.overlap)
        buffer: dict[int, torch.Tensor] = {}
        prev = None                                   # (start, global labels over the whole previous window)
        next_id, wi = 0, 0
        for i in range(0, T, chunk):
            t0 = time.perf_counter()
            z = self.encode(to_tensor(frames[i:i + chunk]), chunk).cpu()
            timing["encode"] += time.perf_counter() - t0
            root.add(z)
            if cache is not None:
                cache.append(z.half())
            if single:
                continue
            for j in range(len(z)):
                buffer[i + j] = z[j]
            while wi < len(wins) and wins[wi][1] <= i + len(z):
                ws, we = wins[wi]
                Z = torch.stack([buffer[t] for t in range(ws, we)])
                disp = None
                if s.flow_links:
                    for t in range(ws, we - 1):
                        if t not in fwd:
                            fwd[t] = flow(t, t + 1)
                    disp = [fwd[t] for t in range(ws, we - 1)]
                t0 = time.perf_counter()
                local = self.tree_labels(Z, disp, s.entities, s.min_cells, s, P)
                timing["tree"] += time.perf_counter() - t0
                if prev is None:
                    gmap = np.arange(int(local.max()) + 1)
                    next_id = len(gmap)
                else:
                    ps, plab = prev
                    shared = ps + len(plab) - ws
                    gmap, next_id = link(plab[ws - ps:], local[:shared], next_id, int(local.max()) + 1)
                glob = gmap[local]
                own_end = wins[wi + 1][0] if wi + 1 < len(wins) else T
                labels[ws:own_end] = glob[:own_end - ws]
                t0 = time.perf_counter()
                for t in range(ws, own_end):
                    content.add(buffer[t], labels[t])
                timing["stats"] += time.perf_counter() - t0
                prev = (ws, glob)
                wi += 1
                keep_from = wins[wi][0] if wi < len(wins) else T
                for t in [t for t in buffer if t < keep_from]:
                    del buffer[t]
        mu_c, S_c = root.result()

        # ---------------- the painting, and the transport
        style_root, style_labels, style_side = self.style_entities(style, s, chunk)
        mu_s, S_s = style_root.result()
        if single:
            tr = single_map(mu_c, S_c, mu_s, S_s, eps)
            K = 1
        else:
            ids = content.ids()
            lut = np.zeros(max(ids) + 1, np.int64)
            lut[ids] = np.arange(len(ids))
            labels = lut[labels]
            K = len(ids)
            tr = fit_transport(content.result(mu_c, S_c, s.cov_shrink), style_side.result(mu_s, S_s, s.cov_shrink),
                               eps, s.cov_blend, s.position_weight, s.unbalanced)
        max_gain = s.max_gain if s.max_gain > 0 else None

        # ---------------- pass 2: memberships, transport, decode
        mem_all = np.ones((T, K, h, w), np.float32)
        out, state, prev_mem = [], None, None
        t0, flow_before = time.perf_counter(), timing["flow"]
        for k, i in enumerate(range(0, T, chunk)):
            if cache is not None:
                z, cache[k] = cache[k].float(), None                    # free each chunk once used
            else:
                z = self.encode(to_tensor(frames[i:i + chunk]), chunk).cpu()
            if not single:
                for j in range(len(z)):
                    t = i + j
                    m = walk(labels[t], K, self.edge_strength(z[j], P), s.walk_steps)
                    if s.temporal > 0 and t > 0:
                        if t not in bwd:
                            bwd[t] = flow(t, t - 1)
                        m = smooth_in_time(m, prev_mem, bwd[t], s.temporal)
                    mem_all[t] = prev_mem = m
            zm = move(z, torch.from_numpy(mem_all[i:i + len(z)]), tr, alpha, max_gain)
            for t in range(zm.shape[0]):
                x, state = self.D.step(zm[t:t + 1].to(self.device), state)
                out.append(to_uint8(x.cpu())[0])
        timing["transport_decode"] = time.perf_counter() - t0 - (timing["flow"] - flow_before)  # flow counted apart
        decoded = np.stack(out)

        # ---------------- colour finish
        t0 = time.perf_counter()
        final = decoded
        if colour > 0:
            if s.colour_mode == "entity" and not single:
                targets = tr.weights() @ style_entity_means(crop_to_multiple(style[None], self.stride)[0],
                                                            style_labels, self.stride)
                final = entity_colour_uint8(decoded, frames, style, mem_all, targets, colour, s.guided_radius,
                                            s.guided_eps)
            else:
                final = mkl_colour_uint8(decoded, style, beta=colour)
        timing["colour"] = time.perf_counter() - t0

        back = [bwd[t] if t in bwd else flow(t, t - 1) for t in range(1, T)] if not single and T > 1 else []
        info = {"entities": K, "style_entities": int(style_labels.max()) + 1,
                "entity_cells": np.bincount(labels.ravel(), minlength=K).tolist(),
                "style_entity_cells": np.bincount(style_labels.ravel()).tolist(),
                "coupling": np.round(tr.pi, 4).tolist(), "entity_w2": [ot.w2 for ot in tr.maps],
                "noise_gain": gains(tr, alpha), "max_gain": max_gain,
                "stability": stability(labels, back) if back else 1.0,
                "windows": len(wins), "content_points": root.n,
                "latents_cached": cache is not None, "latent_cache_mb": round(need, 1),
                "settings": {f.name: getattr(s, f.name) for f in fields(EntityCfg)},
                "seconds": {k: round(v, 2) for k, v in timing.items()}}
        return StylizeResult(frames=final, decoded=decoded, alpha=alpha, colour=colour,
                             w2_latent=float(tr.w2_all), labels=labels.astype(np.int16),
                             style_labels=style_labels.astype(np.int16), info=info)
