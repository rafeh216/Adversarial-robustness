"""Robustness evaluation loop for clean and adversarial accuracy."""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

AttackFn = Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]


def evaluate_robust(
    model: nn.Module,
    loader: DataLoader,
    attack_fn: AttackFn,
    device: torch.device,
    max_samples: Optional[int] = None,
) -> Tuple[float, float]:
    """Evaluate clean and adversarial accuracy (in percent) over *loader*.

    Uses torch.no_grad() for clean and adversarial forward passes while
    allowing attack_fn to compute input gradients as needed.
    """
    model.eval()
    clean_correct = 0
    robust_correct = 0
    total = 0

    for images, labels in loader:
        if max_samples is not None and total >= max_samples:
            break

        if max_samples is not None and total + images.size(0) > max_samples:
            keep = max_samples - total
            images = images[:keep]
            labels = labels[:keep]

        images = images.to(device, non_blocking=(device.type == "cuda")).float()
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        with torch.no_grad():
            clean_logits = model(images)
            clean_preds = clean_logits.argmax(dim=1)
            clean_correct += (clean_preds == labels).sum().item()

        x_adv = attack_fn(model, images, labels)

        with torch.no_grad():
            adv_logits = model(x_adv)
            adv_preds = adv_logits.argmax(dim=1)
            robust_correct += (adv_preds == labels).sum().item()

        total += images.size(0)

    if total == 0:
        return 0.0, 0.0
    return 100.0 * clean_correct / total, 100.0 * robust_correct / total
