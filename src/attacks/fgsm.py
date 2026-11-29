"""Fast Gradient Sign Method (FGSM) attack in [0, 1] pixel space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def fgsm(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Generate L-inf FGSM adversarial examples in [0, 1] pixel space.

    Runs the model in eval() mode and full fp32 (autocast disabled) to
    prevent gradient masking from low-precision arithmetic.
    """
    model.eval()
    x_orig = x.detach().float()

    if eps <= 0.0:
        return x_orig.clamp(0.0, 1.0)

    x_adv = x_orig.clone().requires_grad_(True)
    with torch.amp.autocast(device_type=x_orig.device.type, enabled=False):
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)

    grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
    x_adv = (x_orig + eps * grad.sign()).clamp(0.0, 1.0).detach()
    return x_adv
