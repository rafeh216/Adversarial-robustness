"""Reproducibility utilities (CPU, XPU, CUDA)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from .device import is_xpu_available


def set_seed(seed: int = 0) -> None:
    """Set all RNG seeds for reproducibility across CPU, XPU, and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if is_xpu_available():
        torch.xpu.manual_seed_all(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        pass

    print(f"[SEED] All RNGs set to {seed}.")
