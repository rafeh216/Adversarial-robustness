"""Projected Gradient Descent (PGD) L-inf attack in [0, 1] pixel space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pgd(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    random_start: bool = True,
) -> torch.Tensor:
    """Generate L-inf PGD adversarial examples in [0, 1] pixel space.

    Runs the model in eval() mode and full fp32 (autocast disabled),
    projecting onto the L-inf ball of radius *eps* and clamping to [0, 1]
    at every iteration.
    """
    model.eval()
    x_orig = x.detach().float()

    if eps <= 0.0 or steps <= 0:
        return x_orig.clamp(0.0, 1.0)

    if random_start:
        x_adv = (x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)).clamp(0.0, 1.0)
    else:
        x_adv = x_orig.clone()

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.amp.autocast(device_type=x_orig.device.type, enabled=False):
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)

        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()

        # L-inf projection onto [x_orig - eps, x_orig + eps] and valid [0, 1] range
        delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
        x_adv = torch.clamp(x_orig + delta, min=0.0, max=1.0).detach()

    return x_adv
