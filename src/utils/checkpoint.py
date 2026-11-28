"""
Checkpoint save / load with full resume support (CPU, XPU, CUDA).

A checkpoint stores:
  - model state dict
  - optimizer state dict
  - scheduler state dict (optional)
  - epoch number
  - best metric value
  - Python / NumPy / Torch / XPU / CUDA RNG states
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from .device import get_device, is_xpu_available


def _to_byte_cpu(tensor_or_list: Any) -> Any:
    """Ensure RNG state tensor(s) are CPU uint8 ByteTensors."""
    if isinstance(tensor_or_list, (list, tuple)):
        return [t.cpu().to(torch.uint8) for t in tensor_or_list]
    return tensor_or_list.cpu().to(torch.uint8)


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
    """Load a checkpoint on CPU first, move tensors to *device*, and restore state.

    When *optimizer* is None (evaluation-only load), RNG state restoration
    is skipped.
    """
    target_device = device if device is not None else get_device("auto")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(ckpt["model_state_dict"])
    target.to(target_device)

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(target_device)

    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if optimizer is not None:
        if "rng_python" in ckpt:
            random.setstate(ckpt["rng_python"])
        if "rng_numpy" in ckpt:
            np.random.set_state(ckpt["rng_numpy"])
        if "rng_torch" in ckpt:
            torch.random.set_rng_state(_to_byte_cpu(ckpt["rng_torch"]))
        if (
            "rng_xpu" in ckpt
            and is_xpu_available()
            and hasattr(torch.xpu, "set_rng_state_all")
        ):
            try:
                states: List[torch.Tensor] = _to_byte_cpu(ckpt["rng_xpu"])
                torch.xpu.set_rng_state_all(states)
            except Exception as exc:
                print(f"[WARNING] Failed to restore XPU RNG state: {exc}")
        if "rng_cuda" in ckpt and torch.cuda.is_available():
            try:
                states = _to_byte_cpu(ckpt["rng_cuda"])
                torch.cuda.set_rng_state_all(states)
            except Exception as exc:
                print(f"[WARNING] Failed to restore CUDA RNG state: {exc}")

    epoch = ckpt.get("epoch", 0)
    best = ckpt.get("best_metric", 0.0)
    print(f"[CKPT] Loaded <- {path}  (epoch {epoch}, best={best:.4f})")

    return {"epoch": epoch, "best_metric": best}
