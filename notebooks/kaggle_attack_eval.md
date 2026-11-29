# Running Adversarial Attack Evaluation on Kaggle (CUDA)

Follow these steps in a fresh Kaggle Notebook to evaluate the trained baseline ResNet-18 checkpoints against FGSM, PGD-10, and PGD-20.

## 1. Create a Fresh Kaggle Notebook and Enable GPU
1. Go to Kaggle -> Code -> New Notebook.
2. In **Notebook options**:
   - Set **Accelerator** to `GPU T4 x2` or `GPU P100`.
   - Turn **Internet** ON.
3. Click **Add Input** -> upload or select your Kaggle dataset containing `baseline_outputs.zip`.

## 2. Clone the Repository
```bash
!git clone https://github.com/rafeh216/Adversarial-robustness.git
%cd Adversarial-robustness
```

## 3. Unzip Baseline Checkpoints into the Repository
Replace `<your-dataset-folder>` with the actual folder name under `/kaggle/input/`:
```bash
!unzip -q /kaggle/input/<your-dataset-folder>/baseline_outputs.zip -d .
!ls -lh checkpoints/baseline_seed0/best.pt checkpoints/baseline_seed1/best.pt checkpoints/baseline_seed2/best.pt
```

## 4. Install Dependencies
Kaggle already has PyTorch + torchvision with CUDA preinstalled:
```bash
!pip install -q -r requirements.txt
```

## 5. Run Attack Evaluation (FGSM, PGD-10, PGD-20)
Evaluates all 3 seeds on the full 10,000-image CIFAR-10 test set across eps = [0, 1, 2, 4, 8, 16] / 255 (batch size 500, fp32, eval mode).
If interrupted, re-running skips already-recorded rows in `results/attack_results.csv`:
```bash
!python scripts/eval_attacks.py --exp_name baseline
```

## 6. Summarize and Plot Results
Generates `results/attack_summary.csv`, `results/attack_curve.png`, and prints a Markdown table:
```bash
!python scripts/plot_attacks.py
```

## 7. Package and Download Results
```bash
!zip -r attack_results.zip results/
```
Download `attack_results.zip` from the `/kaggle/working/Adversarial-robustness` Output panel (or via `FileLink("attack_results.zip")`).
