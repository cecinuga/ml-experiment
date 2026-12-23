"""SF-InstUNet v0.1: a U-Net for instance segmentation that is trained in one domain and used in others.

Convolutions, normalisation layers and static per-channel parameters only: no attention, no
transformers, no diffusion.

Model       model (blocks, the skip firewall, SF-InstUNet and the plain U-Net baseline)
Instances   instances (objects to centre / offset / distance maps, and back to objects), metrics (PQ)
Data        scenes (the drawn benchmark and its five domains), augment (style augmentations)
Training    config, losses, training (the loop and the evaluation), tracking (MLflow)

The config loader and the picture grid come from the shared package stwm_utils in ../utils.
"""

import sys
from pathlib import Path

try:
    import stwm_utils  # noqa: F401  installed by `uv sync` (path dependency ../utils)
except ImportError:  # run without installing: use the copy next to this folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

__version__ = "0.1.0"
