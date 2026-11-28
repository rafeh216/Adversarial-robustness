"""
Checkpoint save / load with full resume support (CPU, XPU, CUDA).

A checkpoint stores:
  • model state dict
  • optimizer state dict
  • scheduler state dict (optional)
  • epoch number
  • best metric value
  • Python / NumPy / Torch / XPU / CUDA RNG states
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from .device import get_device, is_xpu_available


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    best_metric: float,
    scheduler: Optional[_LRScheduler] = None,
) -> None:
    """Save a full training checkpoint to *path*."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    state: Dict[str, Any] = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": (
            model.module.state_dict()
            if hasattr(model, "module")
            else model.state_dict()
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.random.get_rng_state(),
    }
    if is_xpu_available() and hasattr(torch.xpu, "get_rng_state_all"):
        state["rng_xpu"] = torch.xpu.get_rng_state_all()
    if torch.cuda.is_available():
        state["rng_cuda"] = torch.cuda.get_rng_state_all()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(state, path)
    print(f"[CKPT] Saved -> {path}  (epoch {epoch}, best={best_metric:.4f})")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load a checkpoint and restore all state."""
    map_loc = device if device is not None else get_device("auto")
    ckpt = torch.load(path, map_location=map_loc, weights_only=False)

    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if "rng_python" in ckpt:
        random.setstate(ckpt["rng_python"])
    if "rng_numpy" in ckpt:
        np.random.set_state(ckpt["rng_numpy"])
    if "rng_torch" in ckpt:
        torch.random.set_rng_state(ckpt["rng_torch"])
    if (
        "rng_xpu" in ckpt
        and is_xpu_available()
        and hasattr(torch.xpu, "set_rng_state_all")
    ):
        torch.xpu.set_rng_state_all(ckpt["rng_xpu"])
    if "rng_cuda" in ckpt and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["rng_cuda"])

    epoch = ckpt.get("epoch", 0)
    best = ckpt.get("best_metric", 0.0)
    print(f"[CKPT] Loaded <- {path}  (epoch {epoch}, best={best:.4f})")

    return {"epoch": epoch, "best_metric": best}
