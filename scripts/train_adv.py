"""
Adversarial training script (PGD-AT and Fast FGSM-AT) for ResNet-18 on CIFAR-10.

Examples:
    # Smoke test on CPU:
    python scripts/train_adv.py --method pgd --epochs 1 --max_train_batches 2 --exp_name smoke_pgd
    python scripts/train_adv.py --method fgsm --epochs 1 --max_train_batches 2 --exp_name smoke_fgsm

    # Full training (40 epochs on CUDA):
    python scripts/train_adv.py --method pgd --seed 0 --epochs 40
    python scripts/train_adv.py --method fgsm --seed 0 --epochs 40
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from src.data import get_dataloaders
from src.engine import (
    adv_train_one_epoch,
    build_optimizer,
    build_scheduler,
    evaluate,
    evaluate_pgd_subset,
)
from src.models import get_model
from src.utils import get_device, load_checkpoint, save_checkpoint, set_seed

EPOCH_LOG_HEADER = (
    "epoch",
    "lr",
    "train_adv_loss",
    "train_adv_acc",
    "val_clean_acc",
    "val_pgd10_acc",
    "time",
)

ADV_TEST_RESULTS_HEADER = (
    "exp_name",
    "seed",
    "method",
    "epochs",
    "best_epoch",
    "test_clean_acc",
    "train_time",
)


def _append_csv_row(csv_path: Path, fieldnames: tuple, row: Dict[str, Any]) -> None:
    """Append a single row to a CSV file with UTF-8 encoding."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_adv_training(
    cfg: Dict[str, Any],
    method: str,
    seed: int,
    epochs: int = 40,
    eps_255: float = 8.0,
    train_steps: int = 7,
    alpha_255: float = 2.0,
    exp_name: Optional[str] = None,
    resume: bool = False,
    max_train_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Run adversarial training and clean test evaluation for one seed."""
    method = method.lower()
    exp = exp_name if exp_name is not None else f"advtrain_{method}"

    run_cfg = dict(cfg)
    run_cfg["seed"] = seed
    run_cfg["epochs"] = epochs

    set_seed(seed)
    device = get_device(run_cfg.get("device", "auto"))

    train_loader, val_loader, test_loader = get_dataloaders(run_cfg)

    # Fixed validation subset of the first 1000 validation images
    val_subset_size = min(1000, len(val_loader.dataset))
    val_subset = Subset(val_loader.dataset, range(val_subset_size))
    val_subset_loader = DataLoader(
        val_subset,
        batch_size=int(run_cfg.get("batch_size", 128)),
        shuffle=False,
        num_workers=int(run_cfg.get("num_workers", 2)),
        pin_memory=(device.type == "cuda"),
    )

    model = get_model(
        run_cfg["model"],
        num_classes=int(run_cfg.get("num_classes", 10)),
    ).to(device)

    optimizer = build_optimizer(model, run_cfg)
    scheduler = build_scheduler(optimizer, run_cfg)

    use_amp = bool(run_cfg.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    eps = float(eps_255) / 255.0
    alpha = (1.25 * eps) if method == "fgsm" else (float(alpha_255) / 255.0)
    steps = 1 if method == "fgsm" else int(train_steps)

    ckpt_dir = PROJECT_ROOT / run_cfg.get("checkpoint_dir", "checkpoints") / f"{exp}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    results_dir = PROJECT_ROOT / run_cfg.get("results_dir", "results")
    epoch_csv = results_dir / f"{exp}_seed{seed}.csv"
    test_csv = results_dir / "advtrain_test_results.csv"

    start_epoch = 1
    best_pgd_acc = -1.0
    best_clean_at_best = -1.0
    best_epoch = 0

    if resume and last_ckpt.exists():
        meta = load_checkpoint(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        start_epoch = int(meta["epoch"]) + 1
        best_pgd_acc = float(meta["best_metric"])
        best_epoch = int(meta["epoch"])
        print(f"[RESUME] Continuing from epoch {start_epoch} (best_pgd10_acc={best_pgd_acc:.2f}%)")
    elif resume:
        print(f"[RESUME] No checkpoint found at {last_ckpt}; starting from epoch 1.")

    total_train_time = 0.0
    prev_train_adv_acc = -1.0
    val_max_samples = 64 if max_train_batches is not None else None
    eval_max_batches = max_train_batches if max_train_batches is not None else None

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_adv_loss, train_adv_acc = adv_train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            method=method,
            eps=eps,
            alpha=alpha,
            steps=steps,
            max_batches=max_train_batches,
        )
        val_clean_acc, val_pgd10_acc = evaluate_pgd_subset(
            model=model,
            val_subset_loader=val_subset_loader,
            device=device,
            eps=8.0 / 255.0,
            steps=10,
            alpha=2.0 / 255.0,
            max_samples=val_max_samples,
        )
        scheduler.step()

        epoch_time = time.perf_counter() - t0
        total_train_time += epoch_time

        print(
            f"[EPOCH {epoch:03d}/{epochs:03d}] ({method.upper()}) lr={current_lr:.5f} | "
            f"adv_loss={train_adv_loss:.4f} adv_acc={train_adv_acc:.2f}% | "
            f"val_clean_acc={val_clean_acc:.2f}% val_pgd10_acc={val_pgd10_acc:.2f}% | "
            f"time={epoch_time:.1f}s"
        )

        # Catastrophic overfitting detector
        if (
            best_pgd_acc >= 0.0
            and (best_pgd_acc - val_pgd10_acc) > 15.0
            and (train_adv_acc >= prev_train_adv_acc or train_adv_acc >= 70.0)
        ):
            print(
                f"[WARNING] Possible catastrophic overfitting at epoch {epoch}: "
                f"val_pgd10_acc dropped from best {best_pgd_acc:.2f}% to {val_pgd10_acc:.2f}% "
                f"while train_adv_acc={train_adv_acc:.2f}%!"
            )
        prev_train_adv_acc = train_adv_acc

        _append_csv_row(
            epoch_csv,
            EPOCH_LOG_HEADER,
            {
                "epoch": epoch,
                "lr": f"{current_lr:.6f}",
                "train_adv_loss": f"{train_adv_loss:.6f}",
                "train_adv_acc": f"{train_adv_acc:.4f}",
                "val_clean_acc": f"{val_clean_acc:.4f}",
                "val_pgd10_acc": f"{val_pgd10_acc:.4f}",
                "time": f"{epoch_time:.2f}",
            },
        )

        is_better = (val_pgd10_acc > best_pgd_acc) or (
            val_pgd10_acc == best_pgd_acc and val_clean_acc > best_clean_at_best
        )
        if is_better:
            best_pgd_acc = val_pgd10_acc
            best_clean_at_best = val_clean_acc
            best_epoch = epoch
            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_pgd_acc,
                scheduler=scheduler,
            )

        save_checkpoint(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_pgd_acc,
            scheduler=scheduler,
        )

    # Evaluate best checkpoint on clean test set
    if best_ckpt.exists():
        load_checkpoint(best_ckpt, model=model, device=device)

    test_loss, test_clean_acc = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        max_batches=eval_max_batches,
    )
    print(
        f"\n[TEST] {exp} (method={method}, seed={seed}, best_epoch={best_epoch}) | "
        f"test_loss={test_loss:.4f} | test_clean_acc={test_clean_acc:.2f}% | "
        f"total_train_time={total_train_time:.1f}s\n"
    )

    result_row = {
        "exp_name": exp,
        "seed": seed,
        "method": method,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "test_clean_acc": f"{test_clean_acc:.4f}",
        "train_time": f"{total_train_time:.2f}",
    }
    _append_csv_row(test_csv, ADV_TEST_RESULTS_HEADER, result_row)
    return result_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adversarial training for ResNet-18 on CIFAR-10.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--method", type=str, choices=["pgd", "fgsm"], default="pgd", help="AT method.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: first seed in config).")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--eps", type=float, default=8.0, help="Perturbation radius in /255.")
    parser.add_argument("--train_steps", type=int, default=7, help="PGD steps during training (pgd only).")
    parser.add_argument("--alpha", type=float, default=2.0, help="PGD step size in /255 (fgsm uses 1.25*eps).")
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=None,
        help="Limit batches per epoch (for CPU smoke tests).",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Experiment name (default: advtrain_<method>).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if present.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size

    seed = args.seed if args.seed is not None else int(cfg["seeds"][0])

    run_adv_training(
        cfg=cfg,
        method=args.method,
        seed=seed,
        epochs=args.epochs,
        eps_255=args.eps,
        train_steps=args.train_steps,
        alpha_255=args.alpha,
        exp_name=args.exp_name,
        resume=args.resume,
        max_train_batches=args.max_train_batches,
    )


if __name__ == "__main__":
    main()
