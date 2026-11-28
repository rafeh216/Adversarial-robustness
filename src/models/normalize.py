"""
Differentiable normalization layer placed *inside* the model.

This keeps input images in [0, 1] so adversarial perturbation budgets
(e.g. ε = 8/255 ≈ 0.031) operate directly in pixel space.  The layer
is part of the computational graph, so gradients flow through it
correctly during both standard training and adversarial attacks.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class Normalize(nn.Module):
    """Channel-wise normalization: ``(x - mean) / std``.

    Parameters
    ----------
    mean : sequence of float – per-channel means.
    std  : sequence of float – per-channel standard deviations.
    """

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        # Register as buffers so they move with .to(device) automatically
        # and are NOT treated as learnable parameters.
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std
