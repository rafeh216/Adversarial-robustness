"""
Sanity tests for preprocessing defenses and BPDA gradients on CPU.

Run from the project root:
    python scripts/test_preproc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from src.attacks import pgd
from src.defenses import BitDepth, DefendedModel, GaussianBlur, JPEG, get_defense_grid
from src.models import get_model
from src.utils import set_seed


def main() -> None:
    set_seed(0)
    device = torch.device("cpu")

    x = torch.rand(4, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (4,), device=device)
    base_model = get_model("resnet18", num_classes=10).to(device)
    base_model.eval()

    # 1. Shape and [0, 1] range for every preprocessing module
    for def_name, param_str, mod in get_defense_grid():
        if mod is None:
            continue
        out = mod(x)
        assert out.shape == x.shape, f"{def_name}({param_str}) changed shape: {out.shape}"
        assert out.min().item() >= 0.0 and out.max().item() <= 1.0, (
            f"{def_name}({param_str}) out of [0, 1]: [{out.min().item()}, {out.max().item()}]"
        )
    print("[PASS] All preprocessing outputs preserve shape and stay in [0, 1].")

    # 2. BitDepth(bits=8) changes input by < 1/255 + 1e-6 per pixel
    bd8 = BitDepth(8)
    out_bd8 = bd8(x)
    max_diff_bd8 = (out_bd8 - x).abs().max().item()
    assert max_diff_bd8 < (1.0 / 255.0) + 1e-6, f"BitDepth(8) diff too large: {max_diff_bd8}"
    print(f"[PASS] BitDepth(8) max abs diff = {max_diff_bd8:.6f} < {1.0 / 255.0 + 1e-6:.6f}")

    # 3. Gradients through each DefendedModel are non-zero and finite (BPDA)
    for def_name, param_str, mod in get_defense_grid():
        defended = DefendedModel(mod, base_model).to(device)
        defended.eval()
        x_in = x.clone().detach().requires_grad_(True)
        logits = defended(x_in)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_in)[0]
        assert torch.isfinite(grad).all(), f"Non-finite gradient for {def_name}({param_str})"
        grad_norm = grad.abs().sum().item()
        assert grad_norm > 0.0, f"Zero gradient for {def_name}({param_str})"
    print("[PASS] Gradients through every DefendedModel are non-zero and finite (BPDA verified).")

    # 4. JPEG quality 75 differs from input but stays close (mean abs diff < 0.05) on smooth/natural images
    grid = torch.linspace(0.0, 1.0, 32, device=device).view(1, 1, 1, 32).expand(4, 3, 32, 32)
    x_smooth = (0.5 * grid + 0.5 * grid.transpose(2, 3)).clamp(0.0, 1.0)
    jpeg75 = JPEG(75)
    out_jpeg = jpeg75(x_smooth)
    mean_diff_jpeg = (out_jpeg - x_smooth).abs().mean().item()
    max_diff_jpeg = (out_jpeg - x_smooth).abs().max().item()
    assert max_diff_jpeg > 0.0, "JPEG(75) produced identical output!"
    assert mean_diff_jpeg < 0.05, f"JPEG(75) mean abs diff too large: {mean_diff_jpeg}"
    print(f"[PASS] JPEG(75) mean abs diff = {mean_diff_jpeg:.6f} < 0.05 (max={max_diff_jpeg:.6f})")

    # 5. Adaptive PGD respects max|x_adv - x| <= eps + 1e-6 and stays in [0, 1]
    eps = 8.0 / 255.0
    steps = 10
    alpha = 2.5 * eps / steps
    for mod in (BitDepth(4), GaussianBlur(0.5, kernel_size=3), JPEG(50)):
        defended = DefendedModel(mod, base_model).to(device)
        x_adv = pgd(defended, x, y, eps=eps, alpha=alpha, steps=steps, random_start=True)
        linf = (x_adv - x).abs().max().item()
        assert linf <= eps + 1e-6, f"Adaptive PGD exceeded eps: {linf}"
        assert x_adv.min().item() >= 0.0 and x_adv.max().item() <= 1.0, "Adaptive PGD out of [0, 1]"
    print(f"[PASS] Adaptive PGD respects L-inf <= {eps + 1e-6:.6f} and [0, 1] range.")

    print("\nAll preprocessing defense sanity checks passed.")


if __name__ == "__main__":
    main()
