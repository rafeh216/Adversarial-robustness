"""Device auto-detection and backend-agnostic helpers (CUDA / CPU / safe XPU)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

_XPU_CONV_TESTED: Optional[bool] = None


def is_xpu_available() -> bool:
    """Return True if PyTorch XPU is present and passes a tiny Conv2d test."""
    global _XPU_CONV_TESTED
    if _XPU_CONV_TESTED is not None:
        return _XPU_CONV_TESTED

    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        _XPU_CONV_TESTED = False
        return False

    try:
        x = torch.randn(1, 3, 8, 8, device="xpu")
        conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1).to("xpu")
        _ = conv(x)
        torch.xpu.synchronize()
        _XPU_CONV_TESTED = True
    except Exception:
        _XPU_CONV_TESTED = False

    return _XPU_CONV_TESTED


def get_device(device_pref: str = "auto") -> torch.device:
    """Return the selected or best available device.

    In 'auto' mode, XPU is only selected if a tiny Conv2d forward succeeds;
    otherwise it falls back to CUDA, then CPU.
    """
    pref = (device_pref or "auto").lower()

    if pref == "auto":
        if is_xpu_available():
            device = torch.device("xpu")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif pref == "xpu":
        if not is_xpu_available():
            raise RuntimeError("Requested device 'xpu', but torch.xpu failed or is unavailable.")
        device = torch.device("xpu")
    elif pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda', but CUDA is not available.")
        device = torch.device("cuda")
    elif pref == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(
            f"Unknown device '{device_pref}'. Expected one of: auto, xpu, cuda, cpu."
        )

    name, mem_gb = get_device_info(device)
    if mem_gb is not None:
        print(f"[DEVICE] Using {device.type.upper()}: {name} ({mem_gb:.2f} GB memory)")
    else:
        print(f"[DEVICE] Using {device.type.upper()}: {name}")
    return device


def get_device_type(device: Optional[torch.device] = None) -> str:
    """Return the device type string ('xpu', 'cuda', or 'cpu')."""
    if device is None:
        device = get_device("auto")
    return device.type


def get_device_info(device: Optional[torch.device] = None) -> Tuple[str, Optional[float]]:
    """Return (device_name, total_memory_gb) with graceful fallbacks."""
    if device is None:
        device = get_device("auto")

    if device.type == "xpu" and is_xpu_available():
        idx = device.index or 0
        try:
            name = torch.xpu.get_device_name(idx)
        except Exception:
            name = "Intel XPU"
        mem_gb: Optional[float] = None
        try:
            props = torch.xpu.get_device_properties(idx)
            total_bytes = getattr(props, "total_memory", None)
            if total_bytes is not None:
                mem_gb = total_bytes / (1024 ** 3)
        except Exception:
            mem_gb = None
        return name, mem_gb

    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        try:
            name = torch.cuda.get_device_name(idx)
        except Exception:
            name = "CUDA GPU"
        mem_gb = None
        try:
            props = torch.cuda.get_device_properties(idx)
            total_bytes = getattr(props, "total_memory", getattr(props, "total_mem", None))
            if total_bytes is not None:
                mem_gb = total_bytes / (1024 ** 3)
        except Exception:
            mem_gb = None
        return name, mem_gb

    return "CPU", None


def synchronize(device: Optional[torch.device] = None) -> None:
    """Synchronize the active accelerator (XPU or CUDA); no-op on CPU."""
    dev_type = device.type if device is not None else get_device_type()
    if dev_type == "xpu" and is_xpu_available():
        torch.xpu.synchronize()
    elif dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
