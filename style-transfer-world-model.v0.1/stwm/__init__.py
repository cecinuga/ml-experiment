"""STWM, the Style Transfer World Model: attention-free video style transfer.

Frozen open-weight convolutional encoder -> clip-level Gaussian optimal transport in
latent space (zero weights, one knob) -> causal convolutional decoder trained by
reconstruction. No attention, no labels, no paired data.

What is specific to v0.1 lives here (the pipeline and its multi-band split); the encoder,
decoder, transport, data, metrics and training stages come from the shared package
stwm_utils in ../utils.
"""

import sys
from pathlib import Path

try:
    import stwm_utils  # noqa: F401  installed by `uv sync` (path dependency ../utils)
except ImportError:  # run without installing: use the copy next to this folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

from stwm_utils.hub import load_env  # noqa: E402

__version__ = "0.1.0"

# HF_TOKEN and HF_HUB_CACHE from this folder's .env, before anything imports huggingface_hub (stwm_utils/hub.py).
load_env(Path(__file__).resolve().parents[1] / ".env")
