"""Device auto-detection utility."""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Return the best available device (CUDA → CPU).

    Prints the selected device and, for CUDA, the GPU name and VRAM.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"[DEVICE] Using CUDA: {name}  ({vram:.1f} GB VRAM)")
    else:
        device = torch.device("cpu")
        print("[DEVICE] CUDA not available — using CPU.")
    return device
