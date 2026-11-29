"""
Summarize and plot adversarial attack evaluation results.

Reads results/attack_results.csv and produces:
  - results/attack_summary.csv (mean and std across seeds per attack & eps_255)
  - results/attack_curve.png (robust accuracy vs eps_255, mean +/- std shaded)
  - Markdown summary table printed to stdout
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize and plot attack results.")
    parser.add_argument(
        "--input",
        type=str,
        default="results/attack_results.csv",
        help="Path to attack_results.csv.",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Directory for attack_summary.csv and attack_curve.png.",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Optional exp_name filter (uses all rows if omitted).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    if not in_path.is_absolute():
        in_path = PROJECT_ROOT / in_path

    if not in_path.exists():
        raise FileNotFoundError(f"Attack results CSV not found: {in_path}")

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path, encoding="utf-8")
    if args.exp_name is not None:
        df = df[df["exp_name"] == args.exp_name]

    if df.empty:
        print("[PLOT] No rows found to summarize.")
        sys.exit(1)

    grouped = (
        df.groupby(["attack", "eps_255"], as_index=False)
        .agg(
            steps=("steps", "first"),
            num_seeds=("seed", "nunique"),
            clean_acc_mean=("clean_acc", "mean"),
            clean_acc_std=("clean_acc", "std"),
            robust_acc_mean=("robust_acc", "mean"),
            robust_acc_std=("robust_acc", "std"),
        )
        .sort_values(["attack", "eps_255"])
    )
    grouped["clean_acc_std"] = grouped["clean_acc_std"].fillna(0.0)
    grouped["robust_acc_std"] = grouped["robust_acc_std"].fillna(0.0)

    summary_path = results_dir / "attack_summary.csv"
    grouped.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"[PLOT] Saved summary -> {summary_path}")

    # Plot robust accuracy vs eps_255
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
    for attack_name, sub in grouped.groupby("attack"):
        sub = sub.sort_values("eps_255")
        x = sub["eps_255"].to_numpy()
        y = sub["robust_acc_mean"].to_numpy()
        s = sub["robust_acc_std"].to_numpy()
        ax.plot(x, y, marker="o", linewidth=2.0, label=attack_name)
        ax.fill_between(x, y - s, y + s, alpha=0.2)

    ax.set_xlabel("Perturbation radius eps (x / 255)", fontsize=11)
    ax.set_ylabel("Robust accuracy (%)", fontsize=11)
    ax.set_title("ResNet-18 CIFAR-10 Robustness vs. Perturbation Radius", fontsize=12)
    ax.set_ylim(-2.0, 102.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Attack", fontsize=10)
    fig.tight_layout()

    curve_path = results_dir / "attack_curve.png"
    fig.savefig(curve_path)
    plt.close(fig)
    print(f"[PLOT] Saved curve   -> {curve_path}\n")

    # Print Markdown summary table
    print("| Attack | Eps (/255) | Steps | Seeds | Clean Acc (%) | Robust Acc (%) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for _, row in grouped.iterrows():
        print(
            f"| {row['attack']} | {row['eps_255']:g} | {int(row['steps'])} | "
            f"{int(row['num_seeds'])} | "
            f"{row['clean_acc_mean']:.2f} +/- {row['clean_acc_std']:.2f} | "
            f"{row['robust_acc_mean']:.2f} +/- {row['robust_acc_std']:.2f} |"
        )


if __name__ == "__main__":
    main()
