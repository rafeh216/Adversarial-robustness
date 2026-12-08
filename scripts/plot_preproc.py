"""
Summarize and plot preprocessing defense results.

Reads results/preproc_results.csv and produces:
  - results/summary_preproc.csv
  - results/fig_preproc_pgd20.png (2 panels: oblivious, adaptive_bpda)
  - results/preproc_table.md (printed and saved)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFENSE_ORDER: List[Tuple[str, str, str]] = [
    ("none", "none", "None (Baseline)"),
    ("bitdepth", "5", "BitDepth (5-bit)"),
    ("bitdepth", "4", "BitDepth (4-bit)"),
    ("bitdepth", "3", "BitDepth (3-bit)"),
    ("gaussian_blur", "0.5", "GaussianBlur (s=0.5)"),
    ("gaussian_blur", "1.0", "GaussianBlur (s=1.0)"),
    ("jpeg", "75", "JPEG (q=75)"),
    ("jpeg", "50", "JPEG (q=50)"),
    ("jpeg", "30", "JPEG (q=30)"),
]


def _fmt(mean_val: float, std_val: Optional[float], n_seeds: int) -> str:
    if n_seeds > 1 and std_val is not None and not np.isnan(std_val):
        return f"{mean_val:.2f} +/- {std_val:.2f}"
    return f"{mean_val:.2f} (n/a)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize and plot preprocessing results.")
    parser.add_argument("--results_dir", type=str, default="results", help="Results directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    in_path = results_dir / "preproc_results.csv"
    if not in_path.exists():
        raise FileNotFoundError(f"Preprocessing results not found: {in_path}")

    df = pd.read_csv(in_path, encoding="utf-8", dtype={"param": str})

    grouped = (
        df.groupby(["defense", "param", "threat", "attack", "eps_255"], as_index=False)
        .agg(
            steps=("steps", "first"),
            n_seeds=("seed", "nunique"),
            clean_acc_mean=("clean_acc", "mean"),
            clean_acc_std=("clean_acc", "std"),
            robust_acc_mean=("robust_acc", "mean"),
            robust_acc_std=("robust_acc", "std"),
        )
    )

    # Save summary_preproc.csv with "n/a" when n_seeds == 1
    out_df = grouped.copy()
    for col in ("clean_acc_mean", "robust_acc_mean"):
        out_df[col] = out_df[col].map(lambda v: f"{v:.4f}")
    for col in ("clean_acc_std", "robust_acc_std"):
        out_df[col] = [
            f"{val:.4f}" if int(n) > 1 and pd.notna(val) else "n/a"
            for val, n in zip(grouped[col], grouped["n_seeds"])
        ]
    summary_path = results_dir / "summary_preproc.csv"
    out_df.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"[PLOT] Saved {summary_path}")

    # Plot PGD-20 robust accuracy vs eps: two panels (oblivious, adaptive_bpda)
    pgd_df = grouped[grouped["attack"].str.startswith("pgd")]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=200, sharey=True)
    cmap = plt.get_cmap("tab10")

    for ax, (threat, panel_title) in zip(
        axes,
        [("oblivious", "Oblivious Attack (against undefended model)"),
         ("adaptive_bpda", "Adaptive BPDA Attack (against DefendedModel)")],
    ):
        sub_t = pgd_df[pgd_df["threat"] == threat]
        for idx, (def_name, param_str, label) in enumerate(DEFENSE_ORDER):
            sub = sub_t[(sub_t["defense"] == def_name) & (sub_t["param"] == param_str)].sort_values("eps_255")
            if sub.empty:
                continue
            color = "#000000" if def_name == "none" else cmap(idx % 10)
            ls = "--" if def_name == "none" else "-"
            x = sub["eps_255"].to_numpy(dtype=float)
            y = sub["robust_acc_mean"].to_numpy(dtype=float)
            s = sub["robust_acc_std"].to_numpy(dtype=float)
            n = sub["n_seeds"].to_numpy(dtype=int)

            ax.plot(x, y, label=label, color=color, linestyle=ls, marker="o", linewidth=2.0, markersize=5)
            mask = (n > 1) & (~np.isnan(s))
            if np.any(mask):
                ax.fill_between(
                    x[mask],
                    np.clip(y[mask] - s[mask], 0.0, 100.0),
                    np.clip(y[mask] + s[mask], 0.0, 100.0),
                    color=color,
                    alpha=0.15,
                )

        ax.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Perturbation radius eps (x / 255)", fontsize=10.5)
        ax.set_ylim(-2.0, 102.0)
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[0].set_ylabel("PGD-20 robust accuracy (%)", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Input Preprocessing Defenses vs. PGD-20 (CIFAR-10, ResNet-18)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.10, 1, 0.94])

    fig_path = results_dir / "fig_preproc_pgd20.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {fig_path}")

    # Build Markdown table
    lines = [
        "| Defense | Clean Acc (%) | Obliv PGD-20 eps=4 (%) | Obliv PGD-20 eps=8 (%) | BPDA PGD-20 eps=4 (%) | BPDA PGD-20 eps=8 (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _lookup(def_name: str, param_str: str, threat: str, eps: float) -> str:
        sub = pgd_df[
            (pgd_df["defense"] == def_name)
            & (pgd_df["param"] == param_str)
            & (pgd_df["threat"] == threat)
            & (pgd_df["eps_255"] == eps)
        ]
        if sub.empty:
            return "n/a"
        r = sub.iloc[0]
        return _fmt(float(r["robust_acc_mean"]), r["robust_acc_std"], int(r["n_seeds"]))

    for def_name, param_str, label in DEFENSE_ORDER:
        sub_def = grouped[(grouped["defense"] == def_name) & (grouped["param"] == param_str)]
        if sub_def.empty:
            continue
        clean_row = sub_def[sub_def["threat"] == "oblivious"].iloc[0]
        clean_str = _fmt(float(clean_row["clean_acc_mean"]), clean_row["clean_acc_std"], int(clean_row["n_seeds"]))
        o4 = _lookup(def_name, param_str, "oblivious", 4.0)
        o8 = _lookup(def_name, param_str, "oblivious", 8.0)
        a4 = _lookup(def_name, param_str, "adaptive_bpda", 4.0)
        a8 = _lookup(def_name, param_str, "adaptive_bpda", 8.0)
        lines.append(f"| {label} | {clean_str} | {o4} | {o8} | {a4} | {a8} |")

    table_md = "\n".join(lines) + "\n"
    table_path = results_dir / "preproc_table.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_md)
    print(f"[PLOT] Saved {table_path}\n")
    print(table_md)


if __name__ == "__main__":
    main()
