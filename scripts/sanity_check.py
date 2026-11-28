"""
Sanity check — verify data loading, model construction, and GPU forward pass.

Run from the project root:
    python scripts/sanity_check.py

What it does:
  1. Loads CIFAR-10 and verifies pixel range is [0, 1].
  2. Builds the ResNet-18 model and prints parameter count.
  3. Runs one forward + backward pass on the GPU with AMP.
  4. Saves a 4×4 grid of sample training images to results/samples.png.
  5. Reports GPU name, VRAM, and rough iteration time.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# ── Make project root importable ──────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
from torchvision.utils import save_image

from src.data import get_dataloaders
from src.models import get_model
from src.utils import set_seed
from src.utils.device import get_device


def main() -> None:
    # ── Load config ───────────────────────────────────────────────────
    cfg_path = PROJECT_ROOT / "configs" / "base.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seeds"][0]
    set_seed(seed)
    cfg["seed"] = seed

    # ── Device ────────────────────────────────────────────────────────
    device = get_device()

    # ── Data ──────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(cfg)

    # Grab a batch for sanity checks
    images, labels = next(iter(train_loader))
    print(f"\n[CHECK] Batch shape : {images.shape}")
    print(f"[CHECK] Pixel min   : {images.min().item():.4f}")
    print(f"[CHECK] Pixel max   : {images.max().item():.4f}")
    assert 0.0 <= images.min() and images.max() <= 1.0, (
        "FAIL: pixel values must be in [0, 1]!"
    )
    print("[CHECK] ✓ Pixel range verified: [0, 1]")

    # ── Save sample grid ──────────────────────────────────────────────
    results_dir = PROJECT_ROOT / cfg.get("results_dir", "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    grid_path = results_dir / "samples.png"
    save_image(images[:16], grid_path, nrow=4, padding=2)
    print(f"[CHECK] Sample grid saved → {grid_path}")

    # ── Model ─────────────────────────────────────────────────────────
    model = get_model(cfg["model"], num_classes=cfg["num_classes"])
    model = model.to(device)

    # ── Forward + backward with AMP ───────────────────────────────────
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("amp", True))
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    # Warm-up pass (not timed)
    with torch.amp.autocast("cuda", enabled=cfg.get("amp", True)):
        logits = model(images)
        loss = criterion(logits, labels)
    scaler.scale(loss).backward()
    optimizer.zero_grad(set_to_none=True)

    # ── Timed iteration ───────────────────────────────────────────────
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.amp.autocast("cuda", enabled=cfg.get("amp", True)):
        logits = model(images)
        loss = criterion(logits, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    preds = logits.argmax(dim=1)
    acc = (preds == labels).float().mean().item() * 100

    # ── Report ────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Sanity Check Summary")
    print(f"{'=' * 60}")
    print(f"  Model         : {cfg['model']}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters    : {total_params:,}")
    if torch.cuda.is_available():
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"  VRAM          : {vram:.1f} GB")
    print(f"  Batch size    : {images.shape[0]}")
    print(f"  Loss          : {loss.item():.4f}")
    print(f"  Accuracy      : {acc:.1f}% (random init, single batch)")
    print(f"  Iteration time: {dt * 1000:.1f} ms")
    print(f"  AMP enabled   : {cfg.get('amp', True)}")
    print(f"{'=' * 60}")
    print("\n✓ All sanity checks passed.\n")


if __name__ == "__main__":
    main()
