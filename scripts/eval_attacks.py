"""
Evaluate trained checkpoints against FGSM and PGD attacks on CIFAR-10.

Examples:
    # Smoke test on CPU:
    python scripts/eval_attacks.py --exp_name smoke --seeds 0 --num_samples 128 --eps_list 0 8

    # Full evaluation across all seeds in config (FGSM, PGD-10, PGD-20):
    python scripts/eval_attacks.py --exp_name baseline
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.attacks import get_attack
from src.data import get_dataloaders
from src.engine import evaluate_robust
from src.models import get_model
from src.utils import get_device, load_checkpoint, set_seed

ATTACK_RESULTS_HEADER = (
    "exp_name",
    "seed",
    "attack",
    "eps_255",
    "steps",
    "clean_acc",
    "robust_acc",
    "num_samples",
)

RowKey = Tuple[str, int, str, float, int, int]


def _parse_attack_spec(spec: str, default_pgd_steps: int) -> Tuple[str, str, int]:
    """Parse an attack spec like 'fgsm', 'pgd10', 'pgd20', or 'pgd'.

    Returns ``(display_name, base_attack, steps)``.
    """
    key = spec.strip().lower()
    if key == "fgsm":
        return "fgsm", "fgsm", 1
    if key == "pgd":
        return f"pgd{default_pgd_steps}", "pgd", default_pgd_steps
    if key.startswith("pgd") and key[3:].isdigit():
        steps = int(key[3:])
        return key, "pgd", steps
    raise ValueError(
        f"Unsupported attack spec '{spec}'. Use 'fgsm', 'pgd', or 'pgd<steps>' (e.g. pgd10, pgd20)."
    )


def _load_existing_rows(csv_path: Path) -> Set[RowKey]:
    """Return set of already-evaluated (exp_name, seed, attack, eps_255, steps, num_samples)."""
    existing: Set[RowKey] = set()
    if not csv_path.exists():
        return existing

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                existing.add(
                    (
                        row["exp_name"],
                        int(row["seed"]),
                        row["attack"],
                        float(row["eps_255"]),
                        int(row["steps"]),
                        int(row["num_samples"]),
                    )
                )
            except (KeyError, ValueError):
                continue
    return existing


def _append_attack_result(csv_path: Path, row: Dict[str, Any]) -> None:
    """Append one evaluation row to attack_results.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ATTACK_RESULTS_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in ATTACK_RESULTS_HEADER})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FGSM and PGD attacks.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--exp_name", type=str, default="baseline", help="Experiment name / checkpoint prefix.")
    parser.add_argument("--ckpt_root", type=str, default="checkpoints", help="Root directory containing checkpoints.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds to evaluate (default: from config).")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of test samples (default: full 10k).")
    parser.add_argument(
        "--attacks",
        type=str,
        nargs="+",
        default=["fgsm", "pgd10", "pgd20"],
        help="Attacks to evaluate (e.g. fgsm pgd10 pgd20).",
    )
    parser.add_argument(
        "--eps_list",
        type=float,
        nargs="+",
        default=[0, 1, 2, 4, 8, 16],
        help="Perturbation radii in units of /255.",
    )
    parser.add_argument("--pgd_steps", type=int, default=10, help="Default PGD steps if 'pgd' is specified.")
    parser.add_argument(
        "--pgd_alpha",
        type=float,
        default=None,
        help="PGD step size in units of /255 (default: 2.5*eps/steps).",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        choices=["best", "last"],
        default="best",
        help="Checkpoint file to load (best or last).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt_root = Path(args.ckpt_root)
    if not ckpt_root.is_absolute():
        ckpt_root = PROJECT_ROOT / ckpt_root

    seeds: List[int] = args.seeds if args.seeds is not None else [int(s) for s in cfg.get("seeds", [0, 1, 2])]
    attack_specs = [_parse_attack_spec(a, args.pgd_steps) for a in args.attacks]
    device = get_device(cfg.get("device", "auto"))

    results_dir = PROJECT_ROOT / cfg.get("results_dir", "results")
    csv_path = results_dir / "attack_results.csv"
    existing = _load_existing_rows(csv_path)

    for seed in seeds:
        set_seed(seed)
        run_cfg = dict(cfg)
        run_cfg["seed"] = seed
        run_cfg["batch_size"] = 500

        _, _, test_loader = get_dataloaders(run_cfg)
        n_eval = args.num_samples if args.num_samples is not None else len(test_loader.dataset)

        ckpt_path = ckpt_root / f"{args.exp_name}_seed{seed}" / f"{args.ckpt}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}. "
                f"Train '{args.exp_name}' for seed {seed} first."
            )

        model = get_model(
            cfg["model"],
            num_classes=int(cfg.get("num_classes", 10)),
        ).to(device)
        load_checkpoint(ckpt_path, model=model, device=device)
        model.eval()
        model.float()

        for attack_name, base_attack, steps in attack_specs:
            for eps_255 in args.eps_list:
                eps = float(eps_255) / 255.0
                row_key: RowKey = (args.exp_name, seed, attack_name, float(eps_255), steps, n_eval)

                if row_key in existing:
                    print(f"[SKIP] {row_key} already in {csv_path}")
                    continue

                if base_attack == "fgsm":
                    attack_fn = get_attack("fgsm", eps=eps)
                    alpha_info = ""
                else:
                    if args.pgd_alpha is not None:
                        alpha = float(args.pgd_alpha) / 255.0
                    else:
                        alpha = (2.5 * eps / steps) if steps > 0 else 0.0
                    attack_fn = get_attack(
                        "pgd",
                        eps=eps,
                        alpha=alpha,
                        steps=steps,
                        random_start=True,
                    )
                    alpha_info = f" alpha={alpha * 255.0:.2f}/255"

                clean_acc, robust_acc = evaluate_robust(
                    model=model,
                    loader=test_loader,
                    attack_fn=attack_fn,
                    device=device,
                    max_samples=args.num_samples,
                )
                print(
                    f"[EVAL] exp={args.exp_name} seed={seed} | "
                    f"attack={attack_name} eps={eps_255}/255 steps={steps}{alpha_info} | "
                    f"clean_acc={clean_acc:.2f}% robust_acc={robust_acc:.2f}% (n={n_eval})"
                )
                _append_attack_result(
                    csv_path,
                    {
                        "exp_name": args.exp_name,
                        "seed": seed,
                        "attack": attack_name,
                        "eps_255": eps_255,
                        "steps": steps,
                        "clean_acc": f"{clean_acc:.4f}",
                        "robust_acc": f"{robust_acc:.4f}",
                        "num_samples": n_eval,
                    },
                )
                existing.add(row_key)


if __name__ == "__main__":
    main()
