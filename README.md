# Brain tumour MRI classification

A research and teaching prototype. **Not a diagnostic tool.**

Four classes: glioma, meningioma, pituitary, no tumour. Built in stages: a CNN
from scratch, then transfer learning, Grad-CAM, segmentation, and an API.

## Where we are: Milestone 1–2

| File | What it does |
|---|---|
| `src/data/splits.py` | Scans the images, fingerprints each one, groups near-duplicates, writes leakage-aware train/val/test splits and train-only normalisation stats |
| `src/data/dataset.py` | Dataset, augmentation, dataloaders, class weights |
| `src/models/custom_cnn.py` | Experiment A: 4-block CNN, ~1.2M parameters (`python -m src.models.custom_cnn` prints the shape trace) |
| `src/evaluation/metrics.py` | Precision, recall, specificity, F1 from a confusion matrix, plus tumour-vs-no-tumour sensitivity |
| `src/training/vanilla_train.py` | The training loop written by hand |
| `src/training/lit_module.py`, `lit_train.py` | The same model and loop in PyTorch Lightning |
| `scripts/make_synthetic_data.py` | Fake images to test the pipeline end to end |

Read `vanilla_train.py` and `lit_module.py` side by side: the docstring at the
top of `lit_module.py` lists exactly what Lightning took over.

## Decisions worth knowing

- **No patient IDs exist in the Kaggle 7,023 set or BRISC**, so a true
  patient-level split is impossible. `splits.py` uses perceptual hashing
  (256-bit dHash) and groups images within a Hamming threshold, then splits by
  group. That catches the known duplicates between the Kaggle set's Training/
  and Testing/ folders. It is a proxy, and we should say so in any write-up.
- **We ignore the dataset's own Training/Testing folders** and re-split
  everything ourselves, for the reason above.
- **The test split is locked.** Neither training script touches it unless you
  pass `--eval-test`. Choose models on validation.
- **The model outputs logits.** `CrossEntropyLoss` applies softmax itself.
- **Checkpoints are chosen on validation macro-F1**, not accuracy, because
  accuracy hides a weak class.
- **Grayscale, 1 channel** for the custom CNN. The ImageNet models in
  Milestone 3 expect 3 channels; we will repeat the channel and use ImageNet
  normalisation there.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
```

## Smoke test on synthetic data

```powershell
python scripts/make_synthetic_data.py --out data/synthetic
python -m src.data.splits --raw-root data/synthetic --out data/splits/synthetic --image-size 128
python -m src.training.vanilla_train --splits data/splits/synthetic --raw-root data/synthetic --image-size 128 --epochs 3 --num-workers 0 --out experiments/smoke_vanilla
python -m src.training.lit_train --splits data/splits/synthetic --raw-root data/synthetic --image-size 128 --epochs 3 --num-workers 0 --out experiments/smoke_lit
```

## Real data

1. Download the Kaggle "Brain Tumor MRI Dataset" (7,023 images) and/or BRISC
   2025, and unzip into `data/raw/kaggle` / `data/raw/brisc`.
2. `python -m src.data.splits --raw-root data/raw/kaggle --out data/splits/kaggle`
   and read what it prints: the nearest-neighbour distance histogram (if the
   gap between the duplicate hump and the rest isn't where `--threshold` sits,
   rerun with a new threshold), duplicate groups, mixed-label groups (label
   noise), and the per-class counts in each split.
3. Train with `--splits data/splits/kaggle --raw-root data/raw/kaggle`. On a
   laptop CPU this is slow; use Colab or Kaggle Notebooks with a GPU.

## Next

- `notebooks/01_data_exploration.ipynb` on the real data
- Milestone 3: ResNet50 and EfficientNet-B0 behind the same LightningModule, Hydra configs
- Cross-dataset test: train on Kaggle, evaluate on BRISC
