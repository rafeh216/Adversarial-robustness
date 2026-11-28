# Adversarial Robustness of Image Classifiers on CIFAR-10

A systematic study of adversarial attacks (FGSM, PGD) against a ResNet-18 classifier trained on CIFAR-10, comparing defenses (adversarial training, input preprocessing) and analyzing the robustness–accuracy trade-off.

## Project Structure

```
adversarial-study/
├── configs/
│   └── base.yaml            # Hyperparameters, paths, attack/defense settings
├── src/
│   ├── data/
│   │   └── cifar10.py       # CIFAR-10 loading with [0,1] pixel range
│   ├── models/
│   │   ├── normalize.py     # In-model normalization layer
│   │   ├── resnet.py        # ResNet-18 adapted for 32×32
│   │   └── factory.py       # get_model() registry
│   └── utils/
│       ├── seed.py          # Reproducibility (set_seed)
│       ├── logger.py        # CSV experiment logger
│       ├── checkpoint.py    # Save/load with resume support
│       └── device.py        # Auto-detect XPU -> CUDA -> CPU
├── scripts/
│   └── sanity_check.py      # Verify data, model, accelerator in one script
├── results/                 # CSV logs, figures (committed)
├── checkpoints/             # Model checkpoints (gitignored)
├── data/                    # CIFAR-10 dataset (gitignored)
├── requirements.txt
├── README.md
└── .gitignore
```

## Key Design Decision

**Normalization is inside the model, not in the data transforms.**  
Images are kept in `[0, 1]` throughout the data pipeline so that adversarial perturbation budgets (e.g., ε = 8/255 ≈ 0.031) operate directly in pixel space. A differentiable `Normalize` layer with CIFAR-10 mean/std is the first layer of every model, ensuring gradients flow correctly during both standard training and adversarial attacks.

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

# 2. Install PyTorch + torchvision for Intel Arc XPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
# (Or for NVIDIA CUDA, e.g. cu124:)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Run the sanity check
python scripts/sanity_check.py
```

## Quick Start

```python
from src.data import get_dataloaders
from src.models import get_model
from src.utils import set_seed

set_seed(0)
cfg = {"data_dir": "data", "batch_size": 128, "num_workers": 2, "seed": 0}
train_loader, val_loader, test_loader = get_dataloaders(cfg)
model = get_model("resnet18", num_classes=10)
```

## Roadmap

1. **Prompt 1** ✅ — Project setup, data loading, ResNet-18, utilities, Intel XPU support
2. **Prompt 2** — Standard training loop, evaluation, baselines
3. **Prompt 3** — FGSM & PGD attack implementations
4. **Prompt 4** — Adversarial training defense
5. **Prompt 5** — Input preprocessing defense & comparison
6. **Prompt 6** — Robustness–accuracy trade-off analysis & paper figures
