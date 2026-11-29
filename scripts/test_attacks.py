"""
Sanity tests for FGSM and PGD adversarial attacks on a small batch.

Run from the project root:
    python scripts/test_attacks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml

from src.attacks import fgsm, pgd
from src.data import get_dataloaders
from src.models import get_model
from src.utils import get_device, load_checkpoint, set_seed


def _find_checkpoint(cfg: dict) -> Path | None:
    ckpt_root = PROJECT_ROOT / cfg.get("checkpoint_dir", "checkpoints")
    candidates = [
        ckpt_root / "baseline_seed0" / "best.pt",
        ckpt_root / "smoke_seed0" / "best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def main() -> None:
    cfg_path = PROJECT_ROOT / "configs" / "base.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(0)
    device = get_device(cfg.get("device", "auto"))

    run_cfg = dict(cfg)
    run_cfg["seed"] = 0
    run_cfg["batch_size"] = 32
    _, _, test_loader = get_dataloaders(run_cfg)
    images, labels = next(iter(test_loader))
    images = images.to(device).float()
    labels = labels.to(device)

    model = get_model(
        cfg["model"],
        num_classes=int(cfg.get("num_classes", 10)),
    ).to(device)

    ckpt_path = _find_checkpoint(cfg)
    if ckpt_path is not None:
        load_checkpoint(ckpt_path, model=model, device=device)
        print(f"[TEST_ATTACKS] Loaded checkpoint: {ckpt_path}")
    else:
        print("[TEST_ATTACKS] No checkpoint found; using random-init model.")

    model.eval()

    # 1. eps=0 must produce identical images
    fgsm_zero = fgsm(model, images, labels, eps=0.0)
    pgd_zero = pgd(model, images, labels, eps=0.0, alpha=0.0, steps=10, random_start=True)
    assert torch.allclose(fgsm_zero, images, atol=1e-7), "FGSM with eps=0 modified images!"
    assert torch.allclose(pgd_zero, images, atol=1e-7), "PGD with eps=0 modified images!"
    print("[PASS] eps=0 produces images identical to originals (FGSM & PGD).")

    # 2. Perturbation bound and [0, 1] pixel range at eps = 8/255
    eps = 8.0 / 255.0
    steps = 10
    alpha = 2.5 * eps / steps

    x_fgsm = fgsm(model, images, labels, eps=eps)
    x_pgd = pgd(model, images, labels, eps=eps, alpha=alpha, steps=steps, random_start=True)

    fgsm_linf = (x_fgsm - images).abs().max().item()
    pgd_linf = (x_pgd - images).abs().max().item()
    assert fgsm_linf <= eps + 1e-6, f"FGSM L-inf exceeded eps: {fgsm_linf} > {eps}"
    assert pgd_linf <= eps + 1e-6, f"PGD L-inf exceeded eps: {pgd_linf} > {eps}"
    print(f"[PASS] L-inf bound satisfied: FGSM={fgsm_linf:.6f}, PGD={pgd_linf:.6f} <= {eps + 1e-6:.6f}")

    assert x_fgsm.min().item() >= 0.0 and x_fgsm.max().item() <= 1.0, "FGSM out of [0, 1]!"
    assert x_pgd.min().item() >= 0.0 and x_pgd.max().item() <= 1.0, "PGD out of [0, 1]!"
    print(
        f"[PASS] Pixel range in [0, 1]: "
        f"FGSM=[{x_fgsm.min().item():.4f}, {x_fgsm.max().item():.4f}], "
        f"PGD=[{x_pgd.min().item():.4f}, {x_pgd.max().item():.4f}]"
    )

    # 3. Accuracy ordering check: PGD <= FGSM <= clean (warn if violated on tiny batch)
    with torch.no_grad():
        clean_acc = 100.0 * (model(images).argmax(dim=1) == labels).float().mean().item()
        fgsm_acc = 100.0 * (model(x_fgsm).argmax(dim=1) == labels).float().mean().item()
        pgd_acc = 100.0 * (model(x_pgd).argmax(dim=1) == labels).float().mean().item()

    print(
        f"[INFO] Batch accuracies (n={images.size(0)}): "
        f"clean={clean_acc:.2f}% | fgsm={fgsm_acc:.2f}% | pgd={pgd_acc:.2f}%"
    )
    if not (pgd_acc <= fgsm_acc <= clean_acc):
        print(
            "[WARNING] Accuracy ordering PGD <= FGSM <= clean was violated on this tiny batch "
            "(can happen on random-init or small batch sizes)."
        )
    else:
        print("[PASS] Accuracy ordering verified: PGD <= FGSM <= clean.")

    print("\nAll attack sanity assertions passed.")


if __name__ == "__main__":
    main()
