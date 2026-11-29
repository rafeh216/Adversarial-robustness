"""Adversarial attack registry and implementations."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict

import torch
import torch.nn as nn

from .fgsm import fgsm
from .pgd import pgd

AttackFn = Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]

_ATTACK_REGISTRY: Dict[str, Callable[..., torch.Tensor]] = {
    "fgsm": fgsm,
    "pgd": pgd,
}


def get_attack(name: str, **kwargs: Any) -> AttackFn:
    """Return a bound attack callable ``fn(model, x, y) -> x_adv``."""
    key = name.lower()
    if key not in _ATTACK_REGISTRY:
        available = ", ".join(sorted(_ATTACK_REGISTRY))
        raise ValueError(f"Unknown attack '{name}'. Available: {available}")
    return partial(_ATTACK_REGISTRY[key], **kwargs)


__all__ = ["fgsm", "pgd", "get_attack", "AttackFn"]
