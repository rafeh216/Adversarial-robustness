"""
Run baseline training across all seeds listed in the config.

Skips any seed whose (exp_name, seed) entry already exists in
results/baseline_test_results.csv so Kaggle session restarts do not
repeat finished runs.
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

from scripts.train_baseline import run_training


def _load_completed_runs(results_csv: Path) -> Set[Tuple[str, int]]:
    """Return set of (exp_name, seed) already recorded in baseline_test_results.csv."""
    completed: Set[Tuple[str, int]] = set()
    if not results_csv.exists():
        return completed

    with open(results_csv, "r", encoding="utf-8", newline="") as f:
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
    parser = argparse.ArgumentParser(description="Run baseline training for all seeds.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--exp_name", type=str, default="baseline", help="Experiment name.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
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

    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size

    results_csv = PROJECT_ROOT / cfg.get("results_dir", "results") / "baseline_test_results.csv"
    completed = _load_completed_runs(results_csv)

    seeds = [int(s) for s in cfg.get("seeds", [0, 1, 2])]
    print(f"[RUN_ALL] Experiment='{args.exp_name}' | Seeds={seeds}")

    for seed in seeds:
        if (args.exp_name, seed) in completed:
            print(f"[SKIP] ({args.exp_name}, seed={seed}) already exists in {results_csv}")
            continue

        print(f"\n{'=' * 60}")
        print(f"  Starting training: exp_name={args.exp_name}, seed={seed}")
        print(f"{'=' * 60}")
        run_training(
            cfg=cfg,
            seed=seed,
            exp_name=args.exp_name,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
