"""
Sanity check — verify data loading, model construction, and accelerator forward/backward pass.

Run from the project root:
    python scripts/sanity_check.py

What it does:
  1. Auto-detects device (XPU -> CUDA -> CPU) and prints device info.
  2. Loads CIFAR-10 and verifies pixel range is [0, 1].
  3. Saves a 4x4 grid of sample training images to results/samples.png.
  4. Builds the ResNet-18 model and prints parameter count.
  5. Verifies whether bfloat16 autocast works on the detected device.
  6. Times one full training iteration at batch sizes 64 and 128, and
     estimates time per epoch (45,000 images) for ResNet-18.
"""

from __future__ import annotations

import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Tuple

# ── Make project root importable ──────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
from torchvision.utils import save_image

from src.data import get_dataloaders
from src.models import get_model
from src.utils import get_device, get_device_info, get_device_type, set_seed, synchronize


def _get_amp_setup(
    device_type: str,
    amp_enabled: bool,
    amp_dtype_str: str,
) -> Tuple[torch.dtype | None, bool]:
    """Return ``(autocast_dtype, use_grad_scaler)`` for the given backend.

    - XPU: bfloat16 autocast, no GradScaler.
    - CUDA: float16 + GradScaler (or bfloat16 without GradScaler if requested).
    - CPU: disabled unless explicitly supported; no GradScaler.
    """
    if not amp_enabled or device_type == "cpu":
        return None, False
    if device_type == "xpu":
        return torch.bfloat16, False
    # CUDA
    if amp_dtype_str == "bfloat16":
        return torch.bfloat16, False
    return torch.float16, True


def _check_bf16_autocast(model: torch.nn.Module, device: torch.device) -> bool:
    """Test whether torch.autocast with bfloat16 runs a forward+backward pass."""
    if device.type == "cpu":
        return False
    try:
        x = torch.rand(4, 3, 32, 32, device=device)
        y = torch.zeros(4, dtype=torch.long, device=device)
        criterion = torch.nn.CrossEntropyLoss()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(x)
            loss = criterion(out, y)
        loss.backward()
        model.zero_grad(set_to_none=True)
        synchronize(device)
        return True
    except Exception as exc:
        print(f"[CHECK] bfloat16 autocast failed: {exc}")
        return False


def _benchmark_iteration(
    model: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_scaler: bool,
) -> Tuple[float, float, float]:
    """Run warm-up + timed training iteration for *batch_size*.

    Returns ``(iter_time_s, loss_val, acc_pct)``.
    """
    device_type = get_device_type(device)
    scaler = (
        torch.amp.GradScaler(device_type, enabled=True)
        if use_scaler
        else None
    )
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    images = torch.rand(batch_size, 3, 32, 32, device=device)
    labels = torch.randint(0, 10, (batch_size,), device=device)

    def _step() -> Tuple[torch.Tensor, torch.Tensor]:
        ctx = (
            torch.autocast(device_type=device_type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with ctx:
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return logits, loss

    # Warm-up pass (compiles kernels on first XPU/CUDA run)
    _step()
    synchronize(device)

    # Timed iteration
    synchronize(device)
    t0 = time.perf_counter()
    logits, loss = _step()
    synchronize(device)
    dt = time.perf_counter() - t0

    preds = logits.argmax(dim=1)
    acc = (preds == labels).float().mean().item() * 100.0
    return dt, loss.item(), acc


def main() -> None:
    # -- Load config ---------------------------------------------------
    cfg_path = PROJECT_ROOT / "configs" / "base.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seeds"][0]
    set_seed(seed)
    cfg["seed"] = seed

    # ── Device ────────────────────────────────────────────────────────
    device = get_device(cfg.get("device", "auto"))
    device_type = get_device_type(device)
    dev_name, dev_mem_gb = get_device_info(device)

    # ── Data ──────────────────────────────────────────────────────────
    train_loader, _, _ = get_dataloaders(cfg)
    images, _ = next(iter(train_loader))
    print(f"\n[CHECK] Batch shape : {images.shape}")
    print(f"[CHECK] Pixel min   : {images.min().item():.4f}")
    print(f"[CHECK] Pixel max   : {images.max().item():.4f}")
    assert 0.0 <= images.min() and images.max() <= 1.0, (
        "FAIL: pixel values must be in [0, 1]!"
    )
    print("[CHECK] Pixel range verified: [0, 1]")

    # ── Save sample grid ──────────────────────────────────────────────
    results_dir = PROJECT_ROOT / cfg.get("results_dir", "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    grid_path = results_dir / "samples.png"
    save_image(images[:16], grid_path, nrow=4, padding=2)
    print(f"[CHECK] Sample grid saved -> {grid_path}")

    # ── Model ─────────────────────────────────────────────────────────
    model = get_model(cfg["model"], num_classes=cfg["num_classes"]).to(device)
    total_params = sum(p.numel() for p in model.parameters())

    # ── AMP setup & bfloat16 check ────────────────────────────────────
    amp_enabled = bool(cfg.get("amp", True))
    amp_dtype, use_scaler = _get_amp_setup(
        device_type, amp_enabled, cfg.get("amp_dtype", "bfloat16")
    )
    bf16_ok = _check_bf16_autocast(model, device)

    # ── Benchmarks at batch sizes 64 and 128 ──────────────────────────
    train_samples = 45_000
    dt_64, loss_64, acc_64 = _benchmark_iteration(
        model, 64, device, amp_dtype, use_scaler
    )
    dt_128, loss_128, acc_128 = _benchmark_iteration(
        model, 128, device, amp_dtype, use_scaler
    )

    epoch_64_s = dt_64 * math.ceil(train_samples / 64)
    epoch_128_s = dt_128 * math.ceil(train_samples / 128)

    # ── Report ────────────────────────────────────────────────────────
    print(f"\n{'=' * 62}")
    print("  Sanity Check Summary")
    print(f"{'=' * 62}")
    print(f"  Device type        : {device_type}")
    print(f"  Device name        : {dev_name}")
    if dev_mem_gb is not None:
        print(f"  Device memory      : {dev_mem_gb:.2f} GB")
    print(f"  Model              : {cfg['model']}")
    print(f"  Parameters         : {total_params:,}")
    print(f"  AMP enabled        : {amp_enabled} (dtype={amp_dtype}, scaler={use_scaler})")
    print(f"  bfloat16 autocast  : {'WORKS' if bf16_ok else 'UNAVAILABLE / FAILED'}")
    print(f"  BS=64  iter time   : {dt_64 * 1000:.1f} ms  | est. epoch (45k): {epoch_64_s:.1f} s")
    print(f"  BS=128 iter time   : {dt_128 * 1000:.1f} ms  | est. epoch (45k): {epoch_128_s:.1f} s")
    print(f"  Last batch loss/acc: {loss_128:.4f} / {acc_128:.1f}% (random init)")
    print(f"{'=' * 62}")
    print("\nAll sanity checks passed.\n")


if __name__ == "__main__":
    main()
