"""
Sanity tests for adversarial training (FGSM-AT and PGD-AT) on a tiny batch (CPU).

Run from the project root:
    python scripts/test_adv_train.py
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.engine.adv_train import adv_train_one_epoch, generate_train_adv
from src.models import get_model
from src.utils import set_seed


def main() -> None:
    set_seed(0)
    device = torch.device("cpu")

    x = torch.rand(8, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (8,), device=device)
    eps = 8.0 / 255.0
    alpha = 2.0 / 255.0
    steps = 7

    model = get_model("resnet18", num_classes=10).to(device)
    model.train()

    # 1. Verify perturbation bounds and [0, 1] range for both methods
    for method in ("fgsm", "pgd"):
        x_adv = generate_train_adv(
            model=model,
            x=x,
            y=y,
            method=method,
            eps=eps,
            alpha=alpha,
            steps=steps,
            use_amp=False,
        )
        linf = (x_adv - x).abs().max().item()
        assert linf <= eps + 1e-6, f"{method} exceeded L-inf bound: {linf} > {eps}"
        assert x_adv.min().item() >= 0.0 and x_adv.max().item() <= 1.0, (
            f"{method} out of [0, 1]: [{x_adv.min().item()}, {x_adv.max().item()}]"
        )
        print(
            f"[PASS] {method.upper()} train adv bounds: max|dx|={linf:.6f} <= {eps + 1e-6:.6f}, "
            f"range=[{x_adv.min().item():.4f}, {x_adv.max().item():.4f}]"
        )

    # 2. Verify loss is finite and gradients flow (parameters change after one step)
    tiny_loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)
    for method in ("fgsm", "pgd"):
        m = copy.deepcopy(model)
        before = [p.detach().clone() for p in m.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)

        avg_loss, avg_acc = adv_train_one_epoch(
            model=m,
            loader=tiny_loader,
            optimizer=optimizer,
            scaler=None,
            device=device,
            method=method,
            eps=eps,
            alpha=alpha,
            steps=steps,
        )
        assert math.isfinite(avg_loss), f"{method} returned non-finite loss: {avg_loss}"

        after = [p.detach() for p in m.parameters() if p.requires_grad]
        max_delta = max((a - b).abs().max().item() for a, b in zip(after, before))
        assert max_delta > 0.0, f"{method} parameters did not update after one step!"
        print(
            f"[PASS] {method.upper()} one step: loss={avg_loss:.4f}, acc={avg_acc:.2f}%, "
            f"max_param_delta={max_delta:.6f}"
        )

    print("\nAll adversarial training sanity checks passed.")


if __name__ == "__main__":
    main()
