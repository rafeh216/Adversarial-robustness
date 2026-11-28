"""Reproducibility utilities."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 0) -> None:
    """Set all RNG seeds for reproducibility.

    Covers: Python stdlib, NumPy, PyTorch CPU/CUDA, cuDNN.
    Setting ``torch.backends.cudnn.deterministic = True`` and
    ``benchmark = False`` trades a small amount of speed for
    exact reproducibility across runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic algorithms (may reduce performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # PyTorch ≥ 1.8: opt-in to deterministic algorithms globally
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        # Older PyTorch without warn_only
        pass

    print(f"[SEED] All RNGs set to {seed}.")
