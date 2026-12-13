"""STWM v0.2, the Style Transfer World Model with style moved entity by entity.

v0.1's frozen encoder and trained decoder, unchanged; in between, the clip and the painting are
each split into entities (a Ward merge tree over the latent grid, built over windows of frames and
linked along optical flow), clip entities are matched to painting entities by mixture optimal
transport, and each clip entity is moved by its own map. Zero new trained weights; the optional
neighbour predictor (0.15M) sharpens entity boundaries. No attention, no labels, no paired data.

What is specific to v0.2 lives here; the encoder, decoder, transport, data, metrics and training
stages come from the shared package stwm_utils in ../utils.
"""

import sys
from pathlib import Path

try:
    import stwm_utils  # noqa: F401  installed by `uv sync` (path dependency ../utils)
except ImportError:  # run without installing: use the copy next to this folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

from stwm_utils.hub import load_env  # noqa: E402

__version__ = "0.2.0"

# HF_TOKEN and HF_HUB_CACHE from this folder's .env, before anything imports huggingface_hub (stwm_utils/hub.py).
load_env(Path(__file__).resolve().parents[1] / ".env")
