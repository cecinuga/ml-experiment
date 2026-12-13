"""Predictability affinity: a tiny neighbour predictor whose error marks entity boundaries.

The frozen FCMAE encoder is a masked autoencoder: it predicts hidden pixels, so its latents keep
local colour and texture, and a Ward tree on them groups by colour and texture more than by object
(measured on BSDS500: covering 0.521 against 0.503 for plain Lab colour). The entity proposal's
argument holds for joint-embedding prediction instead, where the target is the hidden part's latent.
This module plays that game on the frozen latent: for each of the 4 directions a pointwise MLP
(192 -> 96 -> 192, 0.15M weights for all four) guesses a cell's neighbour from the cell. Inside an
entity the guess is easy; across a boundary it fails. The error on each grid edge becomes the
edge's boundary strength in the tree (tree.build_tree's beta) and in the random walk. It builds on
Isola et al. 2014 (boundaries from pointwise mutual information) and on the JEPA objective.

Training is self-supervised on the same clips and paintings as the decoder, a few minutes on a
CPU (`train.py affinity`). The predictor starts as "the neighbour equals the cell" (its last layer
is zero) and every number it logs is measured against that copy baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# (dy, dx) of the neighbour each head predicts: right, down, left, up
DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0))


class NeighbourPredictor(nn.Module):
    def __init__(self, channels: int = 192, hidden: int = 96):
        super().__init__()
        self.channels, self.hidden = channels, hidden
        self.heads = nn.ModuleList()
        for _ in DIRS:
            head = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))
            nn.init.zeros_(head[2].weight)
            nn.init.zeros_(head[2].bias)
            self.heads.append(head)

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        """z (B, C, h, w) -> for each direction, the guess of every cell's neighbour there (residual on z)."""
        return [z + head(z) for head in self.heads]

    @staticmethod
    def pairs(z: torch.Tensor, pred: torch.Tensor, d: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(guess, truth) over the cells whose neighbour in direction d is inside the map."""
        dy, dx = DIRS[d]
        h, w = z.shape[-2:]
        ys, yt = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
        xs, xt = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
        return pred[..., ys, xs], z[..., yt, xt]

    def loss(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean squared error of the guesses over all directions, and the same for copying the cell itself."""
        preds = self(z)
        err, copy_ = [], []
        for d, p in enumerate(preds):
            guess, truth = self.pairs(z, p, d)
            err.append((guess - truth).square().mean())
            copy_.append((self.pairs(z, z, d)[0] - truth).square().mean())
        return torch.stack(err).mean(), torch.stack(copy_).mean()

    @torch.no_grad()
    def edge_errors(self, z: torch.Tensor) -> np.ndarray:
        """One frame's latents (C, h, w) -> error across every grid edge, in tree.grid_edges order (right edges,
        then down edges): the mean of the two guesses across the edge (a -> b and b -> a), per channel."""
        r, d, l, u = (p[0] for p in self(z[None]))
        right = 0.5 * (((r[:, :, :-1] - z[:, :, 1:]) ** 2).mean(0) + ((l[:, :, 1:] - z[:, :, :-1]) ** 2).mean(0))
        down = 0.5 * (((d[:, :-1, :] - z[:, 1:, :]) ** 2).mean(0) + ((u[:, 1:, :] - z[:, :-1, :]) ** 2).mean(0))
        return torch.cat([right.reshape(-1), down.reshape(-1)]).double().numpy()


def load_predictor(path: str | Path, device: str = "cpu") -> tuple[NeighbourPredictor, dict]:
    """A predictor saved by `train.py affinity`, and its checkpoint (encoder_spec, stats)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    P = NeighbourPredictor(**ck["predictor_args"])
    P.load_state_dict(ck["predictor"])
    return P.to(device).eval(), ck


# ---------------------------------------------------------------------------- training stage

def train_affinity(cfg, decoder_ckpt: str | None = "checkpoints/decoder.pt", resume: str | None = None) -> Path:
    """Train the neighbour predictor on the frozen encoder's latents. The encoder and its latent statistics come
    from the decoder checkpoint, so the predictor reads exactly the latents STWM moves. Returns the checkpoint
    path (also copied to <ckpt_dir>/affinity.pt, the default the other scripts read)."""
    import shutil

    from stwm_utils.data import fixed_clips
    from stwm_utils.encoders import LatentStats, build_encoder
    from stwm_utils.training import (batches, begin_stage, describe_encoder, encode_clips, encoder_spec,
                                     fit_latent_stats, make_optimizer, make_samplers, optim_step, prepare_data,
                                     save_ckpt)

    af = cfg.affinity
    device, ck, run = begin_stage(cfg, "affinity", "Optional: train the neighbour predictor whose error marks "
                                  "entity boundaries (predictability affinity).", resume)
    with run:
        run.note("What this stage does", "For each of the 4 directions a small pointwise network guesses a latent "
                 "cell's neighbour from the cell. Inside an object that is easy, across a boundary it fails, so the "
                 "error becomes the edge weight of the entity tree. It starts as 'the neighbour equals the cell' and "
                 "every number is measured against that copy baseline.")
        m = run.define_metric
        m("affinity/loss", "Prediction error", "Mean squared error of the neighbour guesses (standardised units).",
          goal="min", group="Training", scale="log", headline=True)
        m("affinity/copy", "Copy error", "The same error for guessing that the neighbour equals the cell.",
          goal="min", group="Training", scale="log")
        m("val/gain_over_copy", "Gain over copying", "Copy error divided by prediction error on held-out clips and "
          "paintings. Above 1 = the predictor knows what tends to sit next to what. Gate: above 1.1.", goal="max",
          group="Validation", headline=True, target=1.1)
        m("optim/lr", "Learning rate", "", group="Optimisation", scale="log")
        run.add_stage("data", "Prepare data")
        run.add_stage("affinity", "Train the neighbour predictor", total_steps=af.steps)
        run.start_stage("data")
        split = prepare_data(cfg, log=run.event)
        train_s, val_vs, val_ps = make_samplers(cfg, split, clip_len=1)
        train_s.painting_ratio = af.painting_ratio
        val = torch.cat([fixed_clips(val_vs, af.val_clips, "video", seed=123),
                         fixed_clips(val_ps, af.val_clips, "painting", seed=124)]) if split.val_paintings else \
            fixed_clips(val_vs, af.val_clips, "video", seed=123)
        run.end_stage("data")

        dec = torch.load(decoder_ckpt, map_location="cpu", weights_only=False) if decoder_ckpt and \
            Path(decoder_ckpt).exists() else None
        spec = dec["encoder_spec"] if dec else encoder_spec(cfg)
        E = build_encoder(**spec).to(device).eval()
        describe_encoder(run, E)
        it = batches(train_s, af.batch_clips, cfg.data.workers, cfg.run.seed)
        stats = LatentStats.from_state(E.info.channels, dec["stats"]).to(device) if dec else \
            fit_latent_stats(E, it, 8, device)
        if not dec:
            run.event(f"no decoder checkpoint at {decoder_ckpt}: latent statistics measured here instead")
        P = NeighbourPredictor(E.info.channels, af.hidden).to(device)
        run.add_model("Neighbour predictor", P, role="affinity", source="trained in this run")
        opt, sched, start = make_optimizer(P.parameters(), af, ck, predictor=P)
        run.set_gate("Predictor beats copying", "pending", threshold="gain > 1.1",
                     description="The neighbour guesses beat 'the neighbour equals the cell' on held-out data.")
        ck_dir = Path(cfg.run.ckpt_dir) / "affinity" / run.id
        run.start_stage("affinity", total_steps=af.steps)
        for step in range(start, af.steps):
            x, _ = next(it)
            with torch.no_grad():
                z = encode_clips(E, stats, x.to(device)).flatten(0, 1)
            loss, copy_ = P.loss(z)
            optim_step(opt, sched, loss, 1.0)
            if step % af.log_every == 0:
                run.log({"affinity/loss": loss.item(), "affinity/copy": copy_.item(),
                         "optim/lr": sched.get_last_lr()[0]}, step=step)
            last = step == af.steps - 1
            if step % af.eval_every == 0 or last:
                with torch.no_grad():
                    P.eval()
                    vl, vc = P.loss(encode_clips(E, stats, val.to(device)).flatten(0, 1))
                    P.train()
                gain = vc.item() / max(vl.item(), 1e-12)
                run.log({"val/gain_over_copy": gain}, step=step)
                run.set_gate("Predictor beats copying", "pass" if gain > 1.1 else "fail", value=round(gain, 3),
                             threshold="gain > 1.1", description="The neighbour guesses beat 'the neighbour equals "
                             "the cell' on held-out data.")
            if (step + 1) % af.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", dict(kind="affinity", step=step + 1, run_id=run.id, config=cfg.to_dict(),
                                                   predictor=P.state_dict(),
                                                   predictor_args=dict(channels=E.info.channels, hidden=af.hidden),
                                                   encoder_spec=spec, stats=stats.state_dict(),
                                                   optimizer=opt.state_dict(), scheduler=sched.state_dict()))
        run.end_stage("affinity")
    out = Path(cfg.run.ckpt_dir) / "affinity.pt"
    shutil.copyfile(ck_dir / "last.pt", out)
    return out
