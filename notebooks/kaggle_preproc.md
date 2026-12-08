# Evaluating Preprocessing Defenses on Kaggle (CUDA)

Follow these steps in a Kaggle Notebook (GPU T4 / P100) to evaluate BitDepth, GaussianBlur, and JPEG defenses under oblivious and adaptive BPDA threat models.

## Cell 1: Enable GPU & Clone the Repository
1. In Kaggle **Notebook options**: set **Accelerator** to `GPU T4 x2` or `GPU P100` and turn **Internet** ON.
2. Attach your uploaded dataset containing `baseline_outputs.zip` (or the extracted `checkpoints/` folder).
3. Run:
```bash
!git clone https://github.com/rafeh216/Adversarial-robustness.git
%cd Adversarial-robustness
```

## Cell 2: Install Dependencies
```bash
!pip install -q -r requirements.txt
```

## Cell 3: Locate and Copy Baseline Checkpoints
Searches `/kaggle/input` for either `baseline_outputs.zip` or a `checkpoints` folder and copies `baseline_seed{0,1,2}/best.pt` into `checkpoints/`:
```python
import glob, shutil, zipfile
from pathlib import Path

zips = glob.glob("/kaggle/input/**/baseline_outputs.zip", recursive=True)
if zips:
    with zipfile.ZipFile(zips[0], "r") as zf:
        zf.extractall(".")
    print("Extracted:", zips[0])
else:
    ckpt_dirs = glob.glob("/kaggle/input/**/checkpoints", recursive=True)
    assert ckpt_dirs, "Could not find baseline_outputs.zip or checkpoints/ under /kaggle/input"
    for seed in (0, 1, 2):
        src = Path(ckpt_dirs[0]) / f"baseline_seed{seed}"
        dst = Path("checkpoints") / f"baseline_seed{seed}"
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print("Copied:", src, "->", dst)
```

## Cell 4: Run Preprocessing Defense Evaluation
Evaluates all 3 seeds across BitDepth (5, 4, 3), GaussianBlur (0.5, 1.0), and JPEG (75, 50, 30) under both `oblivious` (10k) and `adaptive_bpda` (2k) threat models:
```bash
!python scripts/eval_preproc.py --seeds 0 1 2 --ckpt_root checkpoints
```

## Cell 5: Summarize and Plot Results
```bash
!python scripts/plot_preproc.py
```

## Cell 6: Zip Results for Download
```bash
!zip -r preproc_results.zip results/preproc_results.csv results/summary_preproc.csv results/fig_preproc_pgd20.png results/preproc_table.md
```
Download `preproc_results.zip` from the `/kaggle/working/Adversarial-robustness` Output panel.
