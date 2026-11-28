"""
CIFAR-10 data loading with adversarial-work-friendly transforms.

Design decisions for adversarial robustness research:
  • Images are kept in [0, 1] (ToTensor only) so that perturbation
    budgets (e.g. ε = 8/255) are applied directly in pixel space.
  • Normalization with CIFAR-10 mean/std is performed *inside* the model
    via a Normalize layer (see src/models/normalize.py).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from ..utils.device import get_device, get_device_type


# ──────────────────────────────────────────────────────────────────────
# CIFAR-10 channel statistics (computed over training set)
# ──────────────────────────────────────────────────────────────────────
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD:  Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


def get_cifar10_transforms(train: bool = True) -> transforms.Compose:
    """Return transforms that keep pixel values in [0, 1].

    Training: RandomCrop(32, padding=4) → RandomHorizontalFlip → ToTensor.
    Eval/Test: ToTensor only.
    """
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),           # → [0, 1]
        ])
    return transforms.Compose([
        transforms.ToTensor(),               # → [0, 1]
    ])


def _verify_cifar10_path(root: str | Path) -> None:
    """Check that the CIFAR-10 batch files exist under *root*.

    torchvision expects them in ``<root>/cifar-10-batches-py/``.
    If the directory is missing we print a helpful message but still
    allow torchvision to attempt ``download=True``.
    """
    expected_dir = Path(root) / "cifar-10-batches-py"
    if not expected_dir.is_dir():
        print(
            f"[WARNING] CIFAR-10 batch files not found at:\n"
            f"  {expected_dir}\n"
            f"  torchvision will try to download them into {root}.\n"
            f"  If you have already downloaded the data, make sure the\n"
            f"  'cifar-10-batches-py' folder is directly inside '{root}'.",
            file=sys.stderr,
        )
    else:
        n_files = len(list(expected_dir.iterdir()))
        print(f"[INFO] Found CIFAR-10 data at {expected_dir} ({n_files} files).")


def get_dataloaders(
    cfg: Dict[str, Any],
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train / validation / test DataLoaders from *cfg*.

    Expected config keys
    --------------------
    data_dir        : str   – root directory for CIFAR-10 (default "data")
    batch_size      : int   – mini-batch size (default 128)
    num_workers     : int   – DataLoader workers (default 2, Windows-safe)
    val_split       : int   – number of validation examples (default 5000)
    seed            : int   – RNG seed for the train/val split (default 0)

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    data_dir:    str = cfg.get("data_dir", "data")
    batch_size:  int = cfg.get("batch_size", 128)
    num_workers: int = cfg.get("num_workers", 2)
    val_size:    int = cfg.get("val_split", 5000)
    seed:        int = cfg.get("seed", 0)

    _verify_cifar10_path(data_dir)

    # ── Datasets ──────────────────────────────────────────────────────
    full_train = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=get_cifar10_transforms(train=True),
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=get_cifar10_transforms(train=False),
    )

    # ── Train / Val split (deterministic) ─────────────────────────────
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        full_train, [train_size, val_size], generator=generator,
    )

    # Validation images should NOT use train-time augmentation.
    # We wrap the val subset so its underlying dataset uses eval transforms.
    # Since random_split returns Subsets sharing the same dataset reference,
    # we create a separate dataset instance for validation.
    val_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=get_cifar10_transforms(train=False),
    )
    val_subset = Subset(val_dataset, val_subset.indices)

    print(
        f"[DATA] Train: {len(train_subset)} | Val: {len(val_subset)} | "
        f"Test: {len(test_dataset)}"
    )

    # ── DataLoaders ───────────────────────────────────────────────────
    device_type = get_device_type(get_device(cfg.get("device", "auto")))
    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device_type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    train_loader = DataLoader(
        train_subset, shuffle=True, drop_last=True, **loader_kwargs,
    )
    val_loader = DataLoader(
        val_subset, shuffle=False, **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset, shuffle=False, **loader_kwargs,
    )

    return train_loader, val_loader, test_loader
