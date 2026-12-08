"""
Evaluate input-preprocessing defenses on baseline ResNet-18 checkpoints
under oblivious and adaptive (BPDA) threat models.

Examples:
    # CPU smoke test:
    python scripts/eval_preproc.py --seeds 0 --eps_list 0 8 --num_samples_oblivious 64 --num_samples_adaptive 32 --ckpt_root checkpoints

    # Full evaluation on Kaggle (CUDA):
    python scripts/eval_preproc.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from src.attacks import fgsm, pgd
from src.data import get_dataloaders
from src.defenses import DefendedModel, get_defense_grid
from src.models import get_model
from src.utils import get_device, load_checkpoint, set_seed

PREPROC_HEADER = (
    "exp_name",
    "seed",
    "defense",
    "param",
    "threat",
    "attack",
    "eps_255",
    "steps",
    "clean_acc",
    "robust_acc",
    "num_samples",
)

RowKey = Tuple[str, int, str, str, str, str, float, int, int]


def _load_existing_rows(csv_path: Path) -> Set[RowKey]:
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
                        row["defense"],
                        row["param"],
                        row["threat"],
                        row["attack"],
                        float(row["eps_255"]),
                        int(row["steps"]),
                        int(row["num_samples"]),
                    )
                )
            except (KeyError, ValueError):
                continue
    return existing


def _append_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PREPROC_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in PREPROC_HEADER})


def _make_subset_loader(
    dataset: torch.utils.data.Dataset,
    num_samples: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> Tuple[DataLoader, int]:
    n = min(int(num_samples), len(dataset))
    subset = Subset(dataset, range(n))
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    return loader, n


@torch.no_grad()
def _eval_clean(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=(device.type == "cuda")).float()
        labels = labels.to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(device_type=device.type, enabled=False):
            logits = model(images)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


def _generate_adversarial_batches(
    target_model: torch.nn.Module,
    loader: DataLoader,
    attack_type: str,
    eps: float,
    steps: int,
    device: torch.device,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Generate adversarial batches against *target_model* (stored on CPU)."""
    target_model.eval()
    adv_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    alpha = (2.5 * eps / steps) if steps > 0 else 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=(device.type == "cuda")).float()
        labels = labels.to(device, non_blocking=(device.type == "cuda"))

        if eps <= 0.0:
            x_adv = images.detach()
        elif attack_type == "fgsm":
            x_adv = fgsm(target_model, images, labels, eps=eps)
        else:
            x_adv = pgd(
                target_model,
                images,
                labels,
                eps=eps,
                alpha=alpha,
                steps=steps,
                random_start=True,
            )

        adv_batches.append((x_adv.cpu(), labels.cpu()))
    return adv_batches


@torch.no_grad()
def _eval_on_batches(
    model: torch.nn.Module,
    batches: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for x_cpu, y_cpu in batches:
        x = x_cpu.to(device, non_blocking=(device.type == "cuda")).float()
        y = y_cpu.to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(device_type=device.type, enabled=False):
            logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    return 100.0 * correct / total if total > 0 else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate preprocessing defenses.")
    parser.add_argument("--config", type=str, default="configs/base.yaml", help="Path to YAML config.")
    parser.add_argument("--exp_name", type=str, default="baseline", help="Checkpoint experiment prefix.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seeds to evaluate.")
    parser.add_argument(
        "--eps_list",
        type=float,
        nargs="+",
        default=[0, 2, 4, 8],
        help="Perturbation radii in /255.",
    )
    parser.add_argument("--num_samples_oblivious", type=int, default=10000, help="Test samples for oblivious.")
    parser.add_argument("--num_samples_adaptive", type=int, default=2000, help="Test samples for adaptive_bpda.")
    parser.add_argument("--ckpt_root", type=str, default="checkpoints", help="Root checkpoint directory.")
    parser.add_argument("--pgd_steps", type=int, default=20, help="PGD steps.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto | cuda | cpu | xpu.")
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

    device = get_device(args.device)
    results_dir = PROJECT_ROOT / cfg.get("results_dir", "results")
    csv_path = results_dir / "preproc_results.csv"
    existing = _load_existing_rows(csv_path)

    pgd_name = f"pgd{args.pgd_steps}"
    attack_specs = [
        ("fgsm", "fgsm", 1),
        (pgd_name, "pgd", int(args.pgd_steps)),
    ]

    for seed in args.seeds:
        set_seed(seed)
        run_cfg = dict(cfg)
        run_cfg["seed"] = seed
        run_cfg["batch_size"] = 500
        run_cfg["device"] = args.device

        _, _, full_test_loader = get_dataloaders(run_cfg)
        test_ds = full_test_loader.dataset
        num_workers = int(run_cfg.get("num_workers", 2))

        obliv_loader, n_obliv = _make_subset_loader(test_ds, args.num_samples_oblivious, 500, num_workers, device)
        adapt_loader, n_adapt = _make_subset_loader(test_ds, args.num_samples_adaptive, 500, num_workers, device)

        base_model = get_model(cfg["model"], num_classes=int(cfg.get("num_classes", 10))).to(device)
        ckpt_path = ckpt_root / f"{args.exp_name}_seed{seed}" / "best.pt"
        if ckpt_path.exists():
            load_checkpoint(ckpt_path, model=base_model, device=device)
        elif args.num_samples_oblivious < 10000 or args.num_samples_adaptive < 2000:
            print(
                f"[WARNING] Checkpoint not found at {ckpt_path}; "
                f"using randomly initialized model for smoke test."
            )
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        base_model.eval()
        base_model.float()

        defense_grid = get_defense_grid()

        # Cache oblivious adversarial examples generated against base_model
        obliv_cache: Dict[Tuple[str, float], List[Tuple[torch.Tensor, torch.Tensor]]] = {}

        # 1) Oblivious threat model
        for def_name, param_str, preproc_mod in defense_grid:
            if preproc_mod is not None:
                preproc_mod = preproc_mod.to(device)
            defended = DefendedModel(preproc_mod, base_model).to(device)
            defended.eval()
            defended.float()

            needed_any = any(
                (args.exp_name, seed, def_name, param_str, "oblivious", atk_name, float(eps_255), steps, n_obliv)
                not in existing
                for atk_name, _, steps in attack_specs
                for eps_255 in args.eps_list
            )
            if not needed_any:
                print(f"[SKIP] seed={seed} defense={def_name}({param_str}) threat=oblivious")
                continue

            clean_acc = _eval_clean(defended, obliv_loader, device)
            last_summary = ""
            for atk_name, atk_type, steps in attack_specs:
                for eps_255 in args.eps_list:
                    row_key: RowKey = (
                        args.exp_name, seed, def_name, param_str, "oblivious",
                        atk_name, float(eps_255), steps, n_obliv,
                    )
                    if row_key in existing:
                        continue

                    eps = float(eps_255) / 255.0
                    if eps <= 0.0:
                        robust_acc = clean_acc
                    else:
                        cache_key = (atk_name, float(eps_255))
                        if cache_key not in obliv_cache:
                            obliv_cache[cache_key] = _generate_adversarial_batches(
                                base_model, obliv_loader, atk_type, eps, steps, device
                            )
                        robust_acc = _eval_on_batches(defended, obliv_cache[cache_key], device)

                    _append_row(
                        csv_path,
                        {
                            "exp_name": args.exp_name,
                            "seed": seed,
                            "defense": def_name,
                            "param": param_str,
                            "threat": "oblivious",
                            "attack": atk_name,
                            "eps_255": eps_255,
                            "steps": steps,
                            "clean_acc": f"{clean_acc:.4f}",
                            "robust_acc": f"{robust_acc:.4f}",
                            "num_samples": n_obliv,
                        },
                    )
                    existing.add(row_key)
                    if atk_name == pgd_name and float(eps_255) == float(args.eps_list[-1]):
                        last_summary = f"{pgd_name}@eps={eps_255:g}={robust_acc:.2f}%"

            print(
                f"[DONE] seed={seed} | defense={def_name}({param_str}) | threat=oblivious | "
                f"clean={clean_acc:.2f}% | {last_summary} (n={n_obliv})"
            )

        # Free oblivious cache before adaptive evaluation
        obliv_cache.clear()

        # 2) Adaptive BPDA threat model
        for def_name, param_str, preproc_mod in defense_grid:
            if preproc_mod is not None:
                preproc_mod = preproc_mod.to(device)
            defended = DefendedModel(preproc_mod, base_model).to(device)
            defended.eval()
            defended.float()

            needed_any = any(
                (args.exp_name, seed, def_name, param_str, "adaptive_bpda", atk_name, float(eps_255), steps, n_adapt)
                not in existing
                for atk_name, _, steps in attack_specs
                for eps_255 in args.eps_list
            )
            if not needed_any:
                print(f"[SKIP] seed={seed} defense={def_name}({param_str}) threat=adaptive_bpda")
                continue

            clean_acc = _eval_clean(defended, adapt_loader, device)
            last_summary = ""
            for atk_name, atk_type, steps in attack_specs:
                for eps_255 in args.eps_list:
                    row_key = (
                        args.exp_name, seed, def_name, param_str, "adaptive_bpda",
                        atk_name, float(eps_255), steps, n_adapt,
                    )
                    if row_key in existing:
                        continue

                    eps = float(eps_255) / 255.0
                    if eps <= 0.0:
                        robust_acc = clean_acc
                    else:
                        adv_batches = _generate_adversarial_batches(
                            defended, adapt_loader, atk_type, eps, steps, device
                        )
                        robust_acc = _eval_on_batches(defended, adv_batches, device)

                    _append_row(
                        csv_path,
                        {
                            "exp_name": args.exp_name,
                            "seed": seed,
                            "defense": def_name,
                            "param": param_str,
                            "threat": "adaptive_bpda",
                            "attack": atk_name,
                            "eps_255": eps_255,
                            "steps": steps,
                            "clean_acc": f"{clean_acc:.4f}",
                            "robust_acc": f"{robust_acc:.4f}",
                            "num_samples": n_adapt,
                        },
                    )
                    existing.add(row_key)
                    if atk_name == pgd_name and float(eps_255) == float(args.eps_list[-1]):
                        last_summary = f"{pgd_name}@eps={eps_255:g}={robust_acc:.2f}%"

            print(
                f"[DONE] seed={seed} | defense={def_name}({param_str}) | threat=adaptive_bpda | "
                f"clean={clean_acc:.2f}% | {last_summary} (n={n_adapt})"
            )


if __name__ == "__main__":
    main()
