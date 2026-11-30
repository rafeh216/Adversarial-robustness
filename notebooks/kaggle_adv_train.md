# Running Adversarial Training & Evaluation on Kaggle (CUDA)

Follow these steps in a Kaggle Notebook (GPU T4 / P100) to train FGSM-AT and PGD-AT models, evaluate them against FGSM/PGD attacks, and plot the results.

## Cell 1: Enable GPU & Clone the Repository
1. In Kaggle **Notebook options**: set **Accelerator** to `GPU T4 x2` or `GPU P100` and turn **Internet** ON.
2. Run:
```bash
!git clone https://github.com/rafeh216/Adversarial-robustness.git
%cd Adversarial-robustness
```

## Cell 2: Install Dependencies
Kaggle already includes PyTorch + torchvision with CUDA:
```bash
!pip install -q -r requirements.txt
```

## Cell 3: Run Adversarial Training (FGSM-AT then PGD-AT)
Trains `advtrain_fgsm` and `advtrain_pgd` for 40 epochs on seed 0 (auto-skips finished runs and resumes from `last.pt` if interrupted):
```bash
!python scripts/run_adv_all.py --seeds 0
```

## Cell 4: Evaluate Both Models Against Attacks
Runs FGSM, PGD-10, and PGD-20 across eps = [0, 1, 2, 4, 8, 16] / 255 on the full 10,000-image CIFAR-10 test set:
```bash
!python scripts/eval_attacks.py --exp_name advtrain_fgsm --seeds 0
!python scripts/eval_attacks.py --exp_name advtrain_pgd --seeds 0
```

## Cell 5: Plot & Summarize Results
```bash
!python scripts/plot_attacks.py --exp_name advtrain_fgsm
!python scripts/plot_attacks.py --exp_name advtrain_pgd
```

## Cell 6: Package Results and Checkpoints for Download
```bash
!zip -r advtrain_outputs.zip results/ checkpoints/
```
Download `advtrain_outputs.zip` from the `/kaggle/working/Adversarial-robustness` Output panel.
