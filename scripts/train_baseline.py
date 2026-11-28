"""
Baseline training script for ResNet-18 on CIFAR-10.

Examples:
    # Smoke test on CPU (1 epoch, 5 batches):
    python scripts/train_baseline.py --epochs 1 --max_train_batches 5 --exp_name smoke

    # Full training for seed 0:
    python scripts/train_baseline.py --seed 0 --exp_name baseline

    # Resume interrupted training:
    python scripts/train_baseline.py --seed 0 --exp_name baseline --resume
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
import yaml

from src.data import get_dataloaders
from src.engine import build_optimizer, build_scheduler, evaluate, train_one_epoch
from src.models import get_model
from src.utils import (
    CSVLogger,
    get_device,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)

TEST_RESULTS_HEADER = (
    "exp_name",
    "seed",
    "test_acc",
    "test_loss",
    "epochs",
    "train_time",
)


def _append_test_result(results_dir: Path, row: Dict[str, Any]) -> None:
    """Append a final test-set evaluation row to baseline_test_results.csv."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "baseline_test_results.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TEST_RESULTS_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in TEST_RESULTS_HEADER})


def run_training(
    cfg: Dict[str, Any],
    seed: int,
    exp_name: str = "baseline",
    resume: bool = False,
    max_train_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full training and test evaluation for a single seed."""
    run_cfg = dict(cfg)
    run_cfg["seed"] = seed

    set_seed(seed)
    device = get_device(run_cfg.get("device", "auto"))

    train_loader, val_loader, test_loader = get_dataloaders(run_cfg)
    model = get_model(
        run_cfg["model"],
        num_classes=int(run_cfg.get("num_classes", 10)),
    ).to(device)

    optimizer = build_optimizer(model, run_cfg)
    scheduler = build_scheduler(optimizer, run_cfg)

    use_amp = bool(run_cfg.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    epochs = int(run_cfg.get("epochs", 60))
    ckpt_dir = PROJECT_ROOT / run_cfg.get("checkpoint_dir", "checkpoints") / f"{exp_name}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    results_dir = PROJECT_ROOT / run_cfg.get("results_dir", "results")
    logger = CSVLogger(log_dir=results_dir, filename=f"{exp_name}_seed{seed}.csv")

    start_epoch = 1
    best_val_acc = -1.0

    if resume and last_ckpt.exists():
        meta = load_checkpoint(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        start_epoch = int(meta["epoch"]) + 1
        best_val_acc = float(meta["best_metric"])
        print(f"[RESUME] Continuing from epoch {start_epoch} (best_val_acc={best_val_acc:.2f}%)")
    elif resume:
        print(f"[RESUME] No checkpoint found at {last_ckpt}; starting from epoch 1.")

    total_train_time = 0.0
    eval_max_batches = max_train_batches if max_train_batches is not None else None

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            max_batches=max_train_batches,
        )
        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            max_batches=eval_max_batches,
        )
        scheduler.step()

        epoch_time = time.perf_counter() - t0
        total_train_time += epoch_time

        print(
            f"[EPOCH {epoch:03d}/{epochs:03d}] "
            f"lr={current_lr:.5f} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}% | "
            f"time={epoch_time:.1f}s"
        )

        logger.log(
            {
                "experiment": exp_name,
                "model": run_cfg["model"],
                "seed": seed,
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_acc": f"{train_acc:.4f}",
                "val_loss": f"{val_loss:.6f}",
                "val_acc": f"{val_acc:.4f}",
                "lr": f"{current_lr:.6f}",
                "time_s": f"{epoch_time:.2f}",
            }
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_val_acc,
                scheduler=scheduler,
            )

        save_checkpoint(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_val_acc,
            scheduler=scheduler,
        )

    # Evaluate best checkpoint on clean test set
    if best_ckpt.exists():
        load_checkpoint(best_ckpt, model=model, device=device)

    test_loss, test_acc = evaluate(
        model=model,
        loader=test_loader,
        device=device,
        max_batches=eval_max_batches,
    )
    print(
        f"\n[TEST] {exp_name} (seed={seed}) | "
        f"test_loss={test_loss:.4f} | test_acc={test_acc:.2f}% | "
        f"total_train_time={total_train_time:.1f}s\n"
    )

    result_row = {
        "exp_name": exp_name,
        "seed": seed,
        "test_acc": f"{test_acc:.4f}",
        "test_loss": f"{test_loss:.6f}",
        "epochs": epochs,
        "train_time": f"{total_train_time:.2f}",
    }
    _append_test_result(results_dir, result_row)
    return result_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline ResNet-18 on CIFAR-10.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (defaults to first seed in config).")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=None,
        help="Limit number of batches per epoch (for CPU smoke tests).",
    )
    parser.add_argument("--exp_name", type=str, default="baseline", help="Experiment name.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt checkpoint if present.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size

    seed = args.seed if args.seed is not None else int(cfg["seeds"][0])

    run_training(
        cfg=cfg,
        seed=seed,
        exp_name=args.exp_name,
        resume=args.resume,
        max_train_batches=args.max_train_batches,
    )


if __name__ == "__main__":
    main()
