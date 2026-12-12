"""STWM, the Style Transfer World Model: attention-free video style transfer.

Frozen open-weight convolutional encoder -> clip-level Gaussian optimal transport in
latent space (zero weights, one knob) -> causal convolutional decoder trained by
reconstruction. No attention, no labels, no paired data.
"""

from .hub import load_env

__version__ = "0.1.0"

# HF_TOKEN and HF_HUB_CACHE from the project's .env, before anything imports huggingface_hub (stwm/hub.py).
load_env()
