"""
Model factory – single entry point for all architectures.

Usage:
    model = get_model("resnet18", num_classes=10)

Adding a new architecture (e.g. ViT) later:
    1. Implement it in src/models/vit.py.
    2. Register it in the ``_REGISTRY`` dict below.
"""

from __future__ import annotations

from typing import Callable, Dict

import torch.nn as nn

from .resnet import resnet18_cifar


# ──────────────────────────────────────────────────────────────────────
# Registry: name → constructor(num_classes) → nn.Module
# ──────────────────────────────────────────────────────────────────────
_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "resnet18": resnet18_cifar,
    # "vit_tiny": vit_tiny_cifar,  # placeholder for future work
}


def get_model(name: str, num_classes: int = 10) -> nn.Module:
    """Instantiate a model by *name* and print its parameter count.

    Parameters
    ----------
    name        : str – key in the model registry (e.g. ``"resnet18"``).
    num_classes : int – number of output classes (default 10 for CIFAR-10).

    Returns
    -------
    nn.Module – the constructed model (on CPU; caller moves to device).

    Raises
    ------
    ValueError – if *name* is not in the registry.
    """
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(
            f"Unknown model '{name}'. Available: {available}"
        )

    model = _REGISTRY[name](num_classes=num_classes)

    # ── Print parameter count ─────────────────────────────────────────
    total_params = sum(p.numel() for p in model.parameters())
    trainable   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[MODEL] {name}  |  "
        f"Total params: {total_params:,}  |  "
        f"Trainable: {trainable:,}"
    )

    return model
