"""The neighbour predictor: its size, its copy start, its edge errors, its training stage, its use in stylize."""

import json

import numpy as np
import pytest
import torch
from conftest import blobs_clip

from stwm.affinity import NeighbourPredictor, load_predictor
from stwm.pipeline import STWM
from stwm.tree import grid_edges
from stwm_utils.testing import texture


def test_size_and_copy_start():
    P = NeighbourPredictor(192, 96)
    assert sum(p.numel() for p in P.parameters()) == 148_608
    z = torch.randn(2, 192, 5, 7)
    err, copy_ = P.loss(z)
    assert torch.allclose(err, copy_)                               # zero last layer: "the neighbour is the cell"
    e = P.edge_errors(z[0])
    assert e.shape == (len(grid_edges(5, 7)),)
    right = ((z[0, :, :, 1:] - z[0, :, :, :-1]) ** 2).mean(0).reshape(-1)
    assert np.allclose(e[:right.numel()], right.double().numpy(), atol=1e-6)


def test_training_learns_a_simple_rule():
    """Latents where every right neighbour is a fixed rotation of the cell: the predictor must beat copying."""
    torch.manual_seed(0)
    c, h, w = 8, 6, 9
    R = torch.linalg.qr(torch.randn(c, c))[0]
    z = torch.zeros(32, c, h, w)
    z[..., 0] = torch.randn(32, c, h)
    for x in range(1, w):
        z[..., x] = torch.einsum("ij,bjh->bih", R, z[..., x - 1])
    P = NeighbourPredictor(c, 32)
    opt = torch.optim.Adam(P.parameters(), 1e-2)
    for _ in range(150):
        loss, copy_ = P.loss(z)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.75 * copy_.item()


def test_affinity_stage(affinity_ckpt):
    tmp, dec, out = affinity_ckpt
    assert out == tmp / "ck" / "affinity.pt" and out.exists()
    P, ck = load_predictor(out)
    assert P.hidden == 16 and ck["step"] == 6 and ck["encoder_spec"] == torch.load(dec, weights_only=False)["encoder_spec"]
    metas = [json.loads((d / "run.json").read_text()) for d in (tmp / "runs").iterdir()]
    meta = next(m for m in metas if "affinity" in m["tags"])
    assert meta["status"] == "done" and any(g["name"] == "Predictor beats copying" for g in meta["gates"])


def test_stylize_with_the_predictor(affinity_ckpt):
    tmp, dec, out = affinity_ckpt
    torch.manual_seed(0)                    # the smoke encoder is random: seed it so both models are the same
    model = STWM.from_checkpoint(dec)
    frames, style = blobs_clip(5, 48, 64), texture(64, 64, seed=3)
    opts = dict(entities=3, style_entities=2, min_style_cells=4, window=4, overlap=1, fine_regions=40)
    res = model.stylize(frames, style, alpha=0.6, affinity=str(out), **opts)
    assert res.frames.shape == frames.shape and res.info["settings"]["affinity"] == str(out)
    with pytest.raises(FileNotFoundError):
        model.stylize(frames, style, affinity=str(tmp / "missing.pt"), **opts)
