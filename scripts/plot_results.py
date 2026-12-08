"""
Analysis and plotting for baseline vs FGSM-AT vs PGD-AT on CIFAR-10.

Generates:
  - results/summary_by_exp.csv
  - results/results_table.md
  - results/overfitting_check.csv
  - results/fig_pgd20_vs_eps.png
  - results/fig_fgsm_vs_eps.png
  - results/fig_tradeoff.png
  - results/fig_training_curves.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXP_ORDER = ("baseline", "advtrain_fgsm", "advtrain_pgd")
EXP_META: Dict[str, Dict[str, str]] = {
    "baseline": {"label": "Baseline", "color": "#1f77b4", "marker": "o"},
    "advtrain_fgsm": {"label": "FGSM-AT", "color": "#ff7f0e", "marker": "s"},
    "advtrain_pgd": {"label": "PGD-AT", "color": "#2ca02c", "marker": "^"},
}


def _fmt_stat(mean_val: float, std_val: Optional[float], n_seeds: int) -> str:
    if n_seeds > 1 and std_val is not None and not np.isnan(std_val):
        return f"{mean_val:.2f} +/- {std_val:.2f}"
    return f"{mean_val:.2f} (n/a)"


def _compute_grouped(df: pd.DataFrame) -> pd.DataFrame:
    """Group attack_results.csv by (exp_name, attack, eps_255) with exp-level n_seeds."""
    exp_n_seeds = df.groupby("exp_name")["seed"].nunique().to_dict()

    grouped = (
        df.groupby(["exp_name", "attack", "eps_255"], as_index=False)
        .agg(
            steps=("steps", "first"),
            clean_acc_mean=("clean_acc", "mean"),
            clean_acc_std=("clean_acc", "std"),
            robust_acc_mean=("robust_acc", "mean"),
            robust_acc_std=("robust_acc", "std"),
        )
    )
    grouped["n_seeds"] = grouped["exp_name"].map(lambda x: int(exp_n_seeds.get(x, 1)))

    exp_rank = {name: idx for idx, name in enumerate(EXP_ORDER)}
    grouped["_exp_rank"] = grouped["exp_name"].map(lambda x: exp_rank.get(x, 99))
    grouped = grouped.sort_values(["_exp_rank", "attack", "eps_255"]).drop(columns=["_exp_rank"])
    return grouped


def _build_summary(grouped: pd.DataFrame) -> pd.DataFrame:
    """Format summary_by_exp.csv with 'n/a' for std when n_seeds <= 1."""
    cols = [
        "exp_name",
        "attack",
        "eps_255",
        "steps",
        "n_seeds",
        "clean_acc_mean",
        "clean_acc_std",
        "robust_acc_mean",
        "robust_acc_std",
    ]
    out = grouped[cols].copy()
    for col in ("clean_acc_mean", "robust_acc_mean"):
        out[col] = out[col].map(lambda v: f"{v:.4f}")
    for col in ("clean_acc_std", "robust_acc_std"):
        out[col] = [
            f"{val:.4f}" if int(n) > 1 and pd.notna(val) else "n/a"
            for val, n in zip(grouped[col], grouped["n_seeds"])
        ]
    return out


def _plot_attack_vs_eps(
    grouped: pd.DataFrame,
    attack_name: str,
    title: str,
    out_path: Path,
) -> None:
    """Plot robust accuracy vs eps_255 for one attack, one line per experiment."""
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=200)
    sub_atk = grouped[grouped["attack"] == attack_name]

    for exp_name in EXP_ORDER:
        sub = sub_atk[sub_atk["exp_name"] == exp_name].sort_values("eps_255")
        if sub.empty:
            continue
        meta = EXP_META[exp_name]
        x = sub["eps_255"].to_numpy(dtype=float)
        y = sub["robust_acc_mean"].to_numpy(dtype=float)
        std = sub["robust_acc_std"].to_numpy(dtype=float)
        n_seeds = int(sub["n_seeds"].iloc[0])

        ax.plot(
            x,
            y,
            label=meta["label"],
            color=meta["color"],
            marker=meta["marker"],
            linewidth=2.2,
            markersize=6.5,
        )
        # Shade std only where n_seeds > 1
        if n_seeds > 1:
            valid = ~np.isnan(std)
            if np.any(valid):
                ax.fill_between(
                    x[valid],
                    np.clip(y[valid] - std[valid], 0.0, 100.0),
                    np.clip(y[valid] + std[valid], 0.0, 100.0),
                    color=meta["color"],
                    alpha=0.18,
                )

    ax.set_xlabel("Perturbation radius eps (x / 255)", fontsize=11)
    ax.set_ylabel("Robust accuracy (%)", fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.set_xticks([0, 1, 2, 4, 8, 16])
    ax.set_ylim(-2.0, 102.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=10, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_tradeoff(grouped: pd.DataFrame, out_path: Path) -> None:
    """Scatter plot of clean accuracy vs PGD-20 robust accuracy at eps=8."""
    fig, ax = plt.subplots(figsize=(7.0, 5.2), dpi=200)
    sub = grouped[(grouped["attack"] == "pgd20") & (grouped["eps_255"] == 8)]

    offsets = {
        "baseline": (-18, 10),
        "advtrain_fgsm": (10, -14),
        "advtrain_pgd": (-18, 10),
    }

    for exp_name in EXP_ORDER:
        row_df = sub[sub["exp_name"] == exp_name]
        if row_df.empty:
            continue
        row = row_df.iloc[0]
        meta = EXP_META[exp_name]
        x = float(row["clean_acc_mean"])
        y = float(row["robust_acc_mean"])
        n_seeds = int(row["n_seeds"])
        xerr = float(row["clean_acc_std"]) if n_seeds > 1 and pd.notna(row["clean_acc_std"]) else None
        yerr = float(row["robust_acc_std"]) if n_seeds > 1 and pd.notna(row["robust_acc_std"]) else None

        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt=meta["marker"],
            color=meta["color"],
            markersize=9,
            capsize=4,
            elinewidth=1.6,
            label=f"{meta['label']} (n={n_seeds})",
        )
        dx, dy = offsets.get(exp_name, (8, 8))
        ax.annotate(
            f"{meta['label']}\n({x:.1f}%, {y:.1f}%)",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.5,
            color=meta["color"],
            fontweight="bold",
        )

    ax.set_xlabel("Clean test accuracy (%)", fontsize=11)
    ax.set_ylabel("PGD-20 robust accuracy at eps=8/255 (%)", fontsize=11)
    ax.set_title("Robustness-Accuracy Trade-off (CIFAR-10, ResNet-18)", fontsize=12.5, fontweight="bold")
    ax.set_xlim(75.0, 98.0)
    ax.set_ylim(-3.0, 60.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=10, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _load_best_epochs(test_csv: Path) -> Dict[Tuple[str, int], int]:
    """Read best_epoch per (exp_name, seed) from advtrain_test_results.csv."""
    best_epochs: Dict[Tuple[str, int], int] = {}
    if not test_csv.exists():
        return best_epochs
    df = pd.read_csv(test_csv, encoding="utf-8")
    for _, row in df.iterrows():
        exp = str(row.get("exp_name", ""))
        if exp and pd.notna(row.get("seed")) and pd.notna(row.get("best_epoch")):
            best_epochs[(exp, int(row["seed"]))] = int(row["best_epoch"])
    return best_epochs


def _plot_training_curves(results_dir: Path, out_path: Path) -> None:
    """Plot FGSM-AT and PGD-AT seed-0 validation curves."""
    fgsm_csv = results_dir / "advtrain_fgsm_seed0.csv"
    pgd_csv = results_dir / "advtrain_pgd_seed0.csv"
    best_epochs = _load_best_epochs(results_dir / "advtrain_test_results.csv")

    panels = [
        ("advtrain_fgsm", "FGSM-AT (seed 0)", fgsm_csv),
        ("advtrain_pgd", "PGD-AT (seed 0)", pgd_csv),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200, sharey=True)

    for ax, (exp_name, panel_title, csv_path) in zip(axes, panels):
        df = pd.read_csv(csv_path, encoding="utf-8")
        epochs = df["epoch"].to_numpy(dtype=int)
        val_clean = df["val_clean_acc"].to_numpy(dtype=float)
        val_pgd10 = df["val_pgd10_acc"].to_numpy(dtype=float)

        ax.plot(epochs, val_clean, label="Val Clean Acc", color="#1f77b4", linewidth=2.0)
        ax.plot(epochs, val_pgd10, label="Val PGD-10 Acc", color="#d62728", linewidth=2.0)

        best_ep = best_epochs.get((exp_name, 0))
        if best_ep is None:
            best_ep = int(epochs[int(np.argmax(val_pgd10))])
        ax.axvline(
            best_ep,
            color="#444444",
            linestyle="--",
            linewidth=1.5,
            label=f"Best epoch ({best_ep})",
        )

        ax.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylim(0.0, 100.0)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9.5, loc="lower right", frameon=True)

    axes[0].set_ylabel("Validation accuracy (%)", fontsize=10.5)
    fig.suptitle("Adversarial Training Validation Curves (First 1000 Val Images)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _check_overfitting_all_seeds(results_dir: Path) -> pd.DataFrame:
    """Check catastrophic overfitting across all advtrain_fgsm_seed*.csv and advtrain_pgd_seed*.csv."""
    rows: List[Dict[str, object]] = []
    for method in ("fgsm", "pgd"):
        pattern = f"advtrain_{method}_seed*.csv"
        files = sorted(results_dir.glob(pattern))
        for path in files:
            m = re.search(r"_seed(\d+)\.csv$", path.name)
            seed = int(m.group(1)) if m else -1
            df = pd.read_csv(path, encoding="utf-8")
            epochs = df["epoch"].to_numpy(dtype=int)
            val_pgd10 = df["val_pgd10_acc"].to_numpy(dtype=float)

            max_idx = int(np.argmax(val_pgd10))
            max_epoch = int(epochs[max_idx])
            max_val = float(val_pgd10[max_idx])
            final_val = float(val_pgd10[-1])

            running_best = np.maximum.accumulate(val_pgd10)
            max_drop = float(np.max(running_best - val_pgd10))
            catastrophic = bool(max_drop > 15.0)

            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "max_epoch": max_epoch,
                    "max_val_pgd10_acc": f"{max_val:.4f}",
                    "final_val_pgd10_acc": f"{final_val:.4f}",
                    "max_drop": f"{max_drop:.4f}",
                    "catastrophic_overfitting": catastrophic,
                }
            )

    out_df = pd.DataFrame(rows)
    out_path = results_dir / "overfitting_check.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[PLOT] Saved {out_path}\n")

    for r in rows:
        print(f"[OVERFITTING CHECK] method={r['method']} seed={r['seed']}")
        print(f"  Epoch of max val_pgd10_acc : {r['max_epoch']} ({float(r['max_val_pgd10_acc']):.2f}%)")
        print(f"  Final-epoch val_pgd10_acc  : {float(r['final_val_pgd10_acc']):.2f}%")
        print(
            f"  Catastrophic overfitting   : {r['catastrophic_overfitting']} "
            f"(max drop from running best = {float(r['max_drop']):.2f} points; threshold > 15.0)"
        )

    return out_df


def _build_results_table(grouped: pd.DataFrame) -> str:
    """Build Markdown summary table with one row per experiment."""
    lines = [
        "| Experiment | Clean Acc (%) | FGSM eps=8 (%) | PGD-10 eps=8 (%) | PGD-20 eps=8 (%) | PGD-20 eps=16 (%) | n_seeds |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _lookup(exp_name: str, attack: str, eps: float) -> str:
        sub = grouped[
            (grouped["exp_name"] == exp_name)
            & (grouped["attack"] == attack)
            & (grouped["eps_255"] == eps)
        ]
        if sub.empty:
            return "missing"
        row = sub.iloc[0]
        return _fmt_stat(float(row["robust_acc_mean"]), row["robust_acc_std"], int(row["n_seeds"]))

    for exp_name in EXP_ORDER:
        sub_exp = grouped[grouped["exp_name"] == exp_name]
        if sub_exp.empty:
            continue
        label = EXP_META[exp_name]["label"]
        n_seeds = int(sub_exp["n_seeds"].iloc[0])

        clean_sub = sub_exp[(sub_exp["attack"] == "fgsm") & (sub_exp["eps_255"] == 0)]
        if clean_sub.empty:
            clean_sub = sub_exp.iloc[[0]]
        clean_str = _fmt_stat(
            float(clean_sub.iloc[0]["clean_acc_mean"]),
            clean_sub.iloc[0]["clean_acc_std"],
            n_seeds,
        )

        fgsm_8 = _lookup(exp_name, "fgsm", 8)
        pgd10_8 = _lookup(exp_name, "pgd10", 8)
        pgd20_8 = _lookup(exp_name, "pgd20", 8)
        pgd20_16 = _lookup(exp_name, "pgd20", 16)

        lines.append(
            f"| {label} | {clean_str} | {fgsm_8} | {pgd10_8} | {pgd20_8} | {pgd20_16} | {n_seeds} |"
        )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze and plot adversarial robustness results.")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Directory containing CSV results and output figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    attack_csv = results_dir / "attack_results.csv"
    df = pd.read_csv(attack_csv, encoding="utf-8")

    grouped = _compute_grouped(df)

    # Save summary_by_exp.csv with "n/a" for single-seed std
    summary_df = _build_summary(grouped)
    summary_path = results_dir / "summary_by_exp.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"[PLOT] Saved {summary_path}")

    # Generate all 4 figures
    fig1_path = results_dir / "fig_pgd20_vs_eps.png"
    fig2_path = results_dir / "fig_fgsm_vs_eps.png"
    fig3_path = results_dir / "fig_tradeoff.png"
    fig4_path = results_dir / "fig_training_curves.png"

    _plot_attack_vs_eps(
        grouped,
        attack_name="pgd20",
        title="PGD-20 Robust Accuracy vs. Perturbation Radius",
        out_path=fig1_path,
    )
    print(f"[PLOT] Saved {fig1_path}")

    _plot_attack_vs_eps(
        grouped,
        attack_name="fgsm",
        title="FGSM Robust Accuracy vs. Perturbation Radius",
        out_path=fig2_path,
    )
    print(f"[PLOT] Saved {fig2_path}")

    _plot_tradeoff(grouped, out_path=fig3_path)
    print(f"[PLOT] Saved {fig3_path}")

    _plot_training_curves(results_dir, out_path=fig4_path)
    print(f"[PLOT] Saved {fig4_path}")

    # Build, save, and print Markdown table
    table_md = _build_results_table(grouped)
    table_path = results_dir / "results_table.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_md)
    print(f"[PLOT] Saved {table_path}\n")
    print(table_md)

    # Catastrophic overfitting check across all available seeds
    _check_overfitting_all_seeds(results_dir)


if __name__ == "__main__":
    main()
