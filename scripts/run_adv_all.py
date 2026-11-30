"""
Run adversarial training (FGSM-AT then PGD-AT) across specified seeds.

Skips any (exp_name, seed) already present in results/advtrain_test_results.csv
and resumes from last.pt if interrupted.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from scripts.train_adv import run_adv_training


def _load_completed_runs(csv_path: Path) -> Set[Tuple[str, int]]:
    """Return set of (exp_name, seed) already in advtrain_test_results.csv."""
    completed: Set[Tuple[str, int]] = set()
    if not csv_path.exists():
        return completed

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            exp = row.get("exp_name", "")
            seed_str = row.get("seed", "")
            if exp and seed_str != "":
                try:
                    completed.add((exp, int(seed_str)))
                except ValueError:
                    continue
    return completed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FGSM-AT and PGD-AT across seeds.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds to run (default: 0).")
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs per method.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--no_resume", action="store_true", help="Disable auto-resume from last.pt.")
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

    results_csv = PROJECT_ROOT / cfg.get("results_dir", "results") / "advtrain_test_results.csv"
    completed = _load_completed_runs(results_csv)

    methods = ["fgsm", "pgd"]
    print(f"[RUN_ADV_ALL] Methods={methods} | Seeds={args.seeds} | Epochs={args.epochs}")

    for method in methods:
        exp_name = f"advtrain_{method}"
        for seed in args.seeds:
            if (exp_name, seed) in completed:
                print(f"[SKIP] ({exp_name}, seed={seed}) already exists in {results_csv}")
                continue

            print(f"\n{'=' * 60}")
            print(f"  Starting {exp_name} (method={method}, seed={seed})")
            print(f"{'=' * 60}")
            run_adv_training(
                cfg=cfg,
                method=method,
                seed=seed,
                epochs=args.epochs,
                exp_name=exp_name,
                resume=not args.no_resume,
            )


if __name__ == "__main__":
    main()
