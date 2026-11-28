# Running Baseline Training on Kaggle (GPU T4 / P100)

Follow these steps to run the full 3-seed CIFAR-10 ResNet-18 baseline on Kaggle.

## 1. Create a Kaggle Notebook and Enable GPU
1. Go to Kaggle -> Code -> New Notebook.
2. In the right sidebar under **Notebook options**:
   - Set **Accelerator** to `GPU T4 x2` or `GPU P100`.
   - Turn **Internet** ON (needed to clone GitHub and install packages / download CIFAR-10).

## 2. Clone the Repository
Run in a notebook cell:
```bash
!git clone https://github.com/rafeh216/Adversarial-robustness.git
%cd Adversarial-robustness
```

## 3. Provide CIFAR-10 Data (Choose Option A or B)
- **Option A (Automatic download):** Do nothing. `torchvision` will download CIFAR-10 into `data/` automatically on the first run.
- **Option B (Pre-uploaded Kaggle dataset):** If you uploaded `cifar-10-batches-py` as a Kaggle dataset, copy or symlink it into `data/`:
```bash
!mkdir -p data
!cp -r /kaggle/input/<your-cifar10-dataset>/cifar-10-batches-py data/
```

## 4. Install Dependencies
Kaggle already has PyTorch + torchvision with CUDA preinstalled. Install only the remaining packages:
```bash
!pip install -q -r requirements.txt
```

## 5. Run All Seeds
This trains seeds `[0, 1, 2]` for 60 epochs each using CUDA fp16 AMP and saves logs and checkpoints.
If the Kaggle session restarts, re-running this command skips completed seeds and resumes from `last.pt` for any interrupted seed:
```bash
!python scripts/run_all_seeds.py --config configs/base.yaml --exp_name baseline
```

## 6. Package and Download Results and Checkpoints
Zip `results/` and `checkpoints/` so you can download them from the Kaggle Output panel (or via `FileLink`):
```bash
!zip -r baseline_outputs.zip results/ checkpoints/
```
Then click **baseline_outputs.zip** in the `/kaggle/working` Output panel to download it, or run:
```python
from IPython.display import FileLink
FileLink("baseline_outputs.zip")
```
