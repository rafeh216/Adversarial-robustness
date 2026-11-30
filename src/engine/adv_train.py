"""
Adversarial training (PGD-AT and Fast FGSM-AT) and PGD subset evaluation.

Supported methods:
  - "pgd" : Madry PGD adversarial training (random start + multi-step L-inf).
  - "fgsm": Fast FGSM adversarial training (Wong et al., 2020: uniform
            random start in [-eps, eps], step size 1.25*eps, L-inf project).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.attacks import pgd


def generate_train_adv(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    method: str,
    eps: float,
    alpha: float,
    steps: int,
    use_amp: bool = False,
) -> torch.Tensor:
    """Generate training-time adversarial examples with model in train() mode.

    Uses fp16 autocast on CUDA only when use_amp=True; full fp32 on CPU.
    """
    method_key = method.lower()
    if method_key not in ("pgd", "fgsm"):
        raise ValueError(f"Unknown adversarial training method: {method}")

    x_orig = x.detach().float()
    if eps <= 0.0:
        return x_orig.clamp(0.0, 1.0)

    amp_active = bool(use_amp and x_orig.device.type == "cuda")

    # Random start uniformly inside [-eps, eps]
    x_adv = (x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)).clamp(0.0, 1.0)

    if method_key == "fgsm":
        fgsm_step = 1.25 * eps
        x_adv = x_adv.detach().requires_grad_(True)
        ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if amp_active
            else nullcontext()
        )
        with ctx:
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = x_adv.detach() + fgsm_step * grad.sign()
        delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
        return torch.clamp(x_orig + delta, min=0.0, max=1.0).detach()

    # PGD-AT
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if amp_active
            else nullcontext()
        )
        with ctx:
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
        x_adv = torch.clamp(x_orig + delta, min=0.0, max=1.0).detach()

    return x_adv


def adv_train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    method: str = "pgd",
    eps: float = 8.0 / 255.0,
    alpha: float = 2.0 / 255.0,
    steps: int = 7,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Train *model* for one epoch using adversarial examples only.

    Generates adversarial examples with model.train() (BN in train mode)
    and fp16 autocast on CUDA only. Updates weights with GradScaler on CUDA.
    Returns (avg_adv_loss, adv_train_acc_pct).
    """
    model.train()
    amp_active = device.type == "cuda"

    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"AdvTrain({method})", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=amp_active).float()
        labels = labels.to(device, non_blocking=amp_active)

        # Generate adversarial examples in train() mode
        x_adv = generate_train_adv(
            model=model,
            x=images,
            y=labels,
            method=method,
            eps=eps,
            alpha=alpha,
            steps=steps,
            use_amp=amp_active,
        )

        # Final weight update on adversarial examples only
        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if amp_active
            else nullcontext()
        )
        with ctx:
            logits = model(x_adv)
            loss = F.cross_entropy(logits, labels)

        if amp_active and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += bs
        pbar.set_postfix(
            adv_loss=f"{total_loss / total:.4f}",
            adv_acc=f"{100.0 * correct / total:.2f}%",
        )

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, 100.0 * correct / total


def evaluate_pgd_subset(
    model: nn.Module,
    val_subset_loader: DataLoader,
    device: torch.device,
    eps: float = 8.0 / 255.0,
    steps: int = 10,
    alpha: float = 2.0 / 255.0,
    max_samples: Optional[int] = None,
) -> Tuple[float, float]:
    """Evaluate clean and PGD accuracy (in percent) on a fixed validation subset.

    Runs in model.eval() mode and full fp32 (no autocast).
    """
    model.eval()
    clean_correct = 0
    pgd_correct = 0
    total = 0

    for images, labels in val_subset_loader:
        if max_samples is not None and total >= max_samples:
            break
        if max_samples is not None and total + images.size(0) > max_samples:
            keep = max_samples - total
            images = images[:keep]
            labels = labels[:keep]

        images = images.to(device, non_blocking=(device.type == "cuda")).float()
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                clean_logits = model(images)
            clean_correct += (clean_logits.argmax(dim=1) == labels).sum().item()

        x_adv = pgd(
            model=model,
            x=images,
            y=labels,
            eps=eps,
            alpha=alpha,
            steps=steps,
            random_start=True,
        )

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                adv_logits = model(x_adv)
            pgd_correct += (adv_logits.argmax(dim=1) == labels).sum().item()

        total += images.size(0)

    if total == 0:
        return 0.0, 0.0
    return 100.0 * clean_correct / total, 100.0 * pgd_correct / total
