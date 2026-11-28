"""
Checkpoint save / load with full resume support.

A checkpoint stores:
  • model state dict
  • optimizer state dict
  • scheduler state dict (optional)
  • epoch number
  • best metric value
  • Python / NumPy / Torch RNG states (for exact reproducibility)
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    best_metric: float,
    scheduler: Optional[_LRScheduler] = None,
) -> None:
    """Save a full training checkpoint to *path*.

    Parameters
    ----------
    path        : file path for the ``.pt`` checkpoint.
    model       : the model (supports ``DataParallel`` wrapper).
    optimizer   : optimizer whose state is saved.
    epoch       : current epoch number.
    best_metric : best validation metric so far.
    scheduler   : optional LR scheduler.
    """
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
    if torch.cuda.is_available():
        state["rng_cuda"] = torch.cuda.get_rng_state_all()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(state, path)
    print(f"[CKPT] Saved → {path}  (epoch {epoch}, best={best_metric:.4f})")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load a checkpoint and restore all state.

    Parameters
    ----------
    path      : checkpoint file.
    model     : model whose weights are restored.
    optimizer : (optional) optimizer to restore.
    scheduler : (optional) LR scheduler to restore.
    device    : map location for ``torch.load``.

    Returns
    -------
    dict with keys ``epoch``, ``best_metric`` (at minimum).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)

    # Model
    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(ckpt["model_state_dict"])

    # Optimizer
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # Scheduler
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    # RNG states
    if "rng_python" in ckpt:
        random.setstate(ckpt["rng_python"])
    if "rng_numpy" in ckpt:
        np.random.set_state(ckpt["rng_numpy"])
    if "rng_torch" in ckpt:
        torch.random.set_rng_state(ckpt["rng_torch"])
    if "rng_cuda" in ckpt and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["rng_cuda"])

    epoch = ckpt.get("epoch", 0)
    best  = ckpt.get("best_metric", 0.0)
    print(f"[CKPT] Loaded ← {path}  (epoch {epoch}, best={best:.4f})")

    return {"epoch": epoch, "best_metric": best}
