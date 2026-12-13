import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "utils"))
sys.path.insert(0, str(ROOT.parent / "training-dashboard" / "python"))


@pytest.fixture(scope="session")
def tiny_model():
    """STWM v0.2 with a random atto encoder and a small random decoder (non-flat output)."""
    from stwm.pipeline import STWM
    from stwm_utils.decoder import CausalDecoder
    from stwm_utils.encoders import LatentStats, build_encoder

    torch.manual_seed(0)
    enc = build_encoder("convnextv2", variant="convnextv2_atto.fcmae", pretrained=False)
    c = enc.info.channels
    dec = CausalDecoder(c, widths=(32, 16, 16, 8), blocks=(1, 1, 1, 0))
    with torch.no_grad():
        dec.head[1].weight.normal_(0, 0.1)  # the zero-initialised head would make every output flat grey
    return STWM(enc, LatentStats(c), dec)


@pytest.fixture(scope="session")
def smoke_ckpt(tmp_path_factory):
    """A decoder checkpoint from the smoke config (procedural data, random encoder), a few steps."""
    import os

    from stwm.config import load_config
    from stwm_utils.training import train_decoder

    tmp = tmp_path_factory.mktemp("smoke")
    over = [f"run.logdir={tmp / 'runs'}", f"run.ckpt_dir={tmp / 'ck'}", f"data.cache_dir={tmp / 'cache'}",
            "decoder.steps=4", "decoder.eval_every=2", "decoder.sample_every=2", "decoder.ckpt_every=2"]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        ckpt = train_decoder(load_config("configs/smoke.toml", over))
    finally:
        os.chdir(cwd)
    return tmp, ckpt


@pytest.fixture(scope="session")
def affinity_ckpt(smoke_ckpt):
    """The neighbour predictor trained for a few steps on top of the smoke decoder checkpoint."""
    import os

    from stwm.affinity import train_affinity
    from stwm.config import load_config

    tmp, dec = smoke_ckpt
    over = [f"run.logdir={tmp / 'runs'}", f"run.ckpt_dir={tmp / 'ck'}", f"data.cache_dir={tmp / 'cache'}"]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        out = train_affinity(load_config("configs/smoke.toml", over), str(dec))
    finally:
        os.chdir(cwd)
    return tmp, dec, out


def blobs_clip(t: int = 12, h: int = 64, w: int = 96, seed: int = 0) -> np.ndarray:
    """A textured background with two coloured discs moving across it, RGB uint8 (t, h, w, 3)."""
    from stwm_utils.testing import texture

    rng = np.random.default_rng(seed)
    bg = texture(h, w + 2 * t, seed)
    yy, xx = np.mgrid[0:h, 0:w]
    out = []
    for k in range(t):
        f = bg[:, k:k + w].copy()
        for (cy, cx, r, col) in [(h * 0.35, 20 + 2 * k, 12, (220, 40, 40)), (h * 0.65, w - 25 - k, 14, (30, 60, 220))]:
            f[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = col
        out.append(f)
    return np.stack(out) + rng.integers(0, 3, (t, h, w, 3), dtype=np.uint8)
