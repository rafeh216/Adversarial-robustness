"""
Baseline training and evaluation loops (CPU and CUDA).

AMP policy:
  - CUDA: fp16 autocast + GradScaler when amp=True.
  - CPU: no AMP, no GradScaler.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, _LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm


def build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> Optimizer:
    """Build optimizer from config (default: SGD with Nesterov momentum)."""
    opt_cfg = cfg.get("optimizer", {})
    name = opt_cfg.get("name", "sgd").lower()
    lr = float(opt_cfg.get("lr", 0.1))
    weight_decay = float(opt_cfg.get("weight_decay", 5e-4))

    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(opt_cfg.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=bool(opt_cfg.get("nesterov", True)),
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(optimizer: Optimizer, cfg: Dict[str, Any]) -> _LRScheduler:
    """Build cosine LR scheduler with linear warmup from config."""
    sched_cfg = cfg.get("scheduler", {})
    epochs = int(cfg.get("epochs", 60))
    warmup_epochs = int(sched_cfg.get("warmup_epochs", 5))
    eta_min = float(sched_cfg.get("eta_min", 0.0))

    if warmup_epochs <= 0 or epochs <= 1:
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=eta_min)

    if warmup_epochs >= epochs:
        return LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=epochs,
        )

    t_max = max(1, epochs - warmup_epochs)
    warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
    return SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Train *model* for one epoch and return (avg_loss, accuracy_pct).

    AMP (fp16 + GradScaler) is active only on CUDA when use_amp=True.
    """
    model.train()
    criterion = nn.CrossEntropyLoss()

    amp_active = bool(use_amp and device.type == "cuda")
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if amp_active
            else nullcontext()
        )
        with ctx:
            logits = model(images)
            loss = criterion(logits, labels)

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
        pbar.set_postfix(loss=f"{total_loss / total:.4f}", acc=f"{100.0 * correct / total:.2f}%")

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Evaluate *model* on *loader* and return (avg_loss, accuracy_pct)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        logits = model(images)
        loss = criterion(logits, labels)

        bs = images.size(0)
        total_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += bs

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, 100.0 * correct / total
