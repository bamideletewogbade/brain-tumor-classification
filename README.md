# Brain tumour MRI classification

A research and teaching prototype. **Not a diagnostic tool.**

Four classes: glioma, meningioma, pituitary, no tumour. Built in stages: a CNN
from scratch, then transfer learning, Grad-CAM, segmentation, and an API.

## Where we are: Milestone 1–2

| File | What it does |
|---|---|
| `scripts/audit_duplicates.py` | Audits a dataset as distributed: exact and near duplicates, cross-folder leakage, label conflicts, with contact sheets |
| `src/data/splits.py` | Removes copies and listed exclusions, fingerprints each image, groups near-duplicates, writes leakage-aware train/val/test splits and train-only normalisation stats |
| `src/data/dataset.py` | Dataset, augmentation, dataloaders, class weights |
| `src/models/custom_cnn.py` | Experiment A: 4-block CNN, ~1.2M parameters (`python -m src.models.custom_cnn` prints the shape trace) |
| `src/evaluation/metrics.py` | Precision, recall, specificity, F1 from a confusion matrix, plus tumour-vs-no-tumour sensitivity |
| `src/training/vanilla_train.py` | The training loop written by hand |
| `src/training/lit_module.py`, `lit_train.py` | The same model and loop in PyTorch Lightning |
| `src/evaluation/evaluate.py` | Scores any checkpoint (vanilla `.pt` or Lightning `.ckpt`) on one split: metrics, confusion matrix, per-image predictions |
| `src/evaluation/shortcut_analysis.py` | Per-source metrics with confidence intervals, plus an intervention test: does changing only resolution/JPEG quality flip predictions? |
| `src/data/preprocess.py` | Head cropping and acquisition-style augmentation (the shortcut fix; `--crop-head`, `--style-aug`) |
| `src/inference/predictor.py`, `api/main.py` | Single-image inference with warnings and Grad-CAM, served by FastAPI |
| `app/streamlit_app.py` | Web UI over the API |
| `scripts/export_model.py` | Turns a training checkpoint into a deployable model folder with a model card |
| `src/explainability/gradcam.py` | Grad-CAM gallery and how much of the model's attention falls outside the head |
| `notebooks/train_kaggle_gpu.ipynb` | Full training run on a free Kaggle GPU, with a dataset-version check, curves, validation evaluation and error gallery (clones the repo, so needs Kaggle internet) |
| `notebooks/train_kaggle_gpu_offline.ipynb` | Same run with no internet: source files and splits embedded |
| `scripts/build_kaggle_notebooks.py` | Generates both notebooks from `src/` and the committed splits. Rerun after changing either |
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

## Real data: Kaggle "Brain Tumor MRI Dataset" v2

Masoud Nickparvar, 7,200 images, CC BY 4.0. Unzip into `data/raw/kaggle`, then:

```powershell
python scripts/audit_duplicates.py --raw-root data/raw/kaggle --out reports/kaggle_v2_audit
python -m src.data.splits --raw-root data/raw/kaggle --out data/splits/kaggle --threshold 32 --exclude data/exclusions/kaggle_v2.txt
```

The resulting `data/splits/kaggle/` is committed, so everyone trains and tests
on exactly the same images.

### What the audit found

v2 claims duplicates were removed and Training/Testing overlap eliminated. Neither holds:

| Finding | Count |
|---|---|
| Pixel-identical redundant copies | 322 |
| ...of which sets sit in both Training and Testing | 111 sets |
| Near-identical (resized / re-encoded, <=3 of 256 bits) groups spanning Training and Testing | 270 |
| Augmented meningioma images (`*-aug-*`), 103 of them in Testing | 203 |
| Same scan carrying two different labels | 3 |

So scores on the official Testing folder are partly scores on training images.
Full report with contact sheets: [`reports/kaggle_v2_audit/`](reports/kaggle_v2_audit/README.md).

### What we removed (see `data/splits/kaggle/removed.csv`, one reason per image)

- 314 pixel-identical copies and 611 near copies (<=3 bits), keeping the largest version
- 203 augmented images and 2 label-conflict images (`data/exclusions/kaggle_v2.txt`, each with a reason)

7,200 -> **6,070** images. No-tumour drops from 1,800 to 1,056: most of the
removed copies were there. Train with `--class-weights`.

### What we could not fix

The grouping threshold (32 bits) keeps same-scan copies and most neighbouring
slices together, but same-patient slices can sit up to ~42 bits apart while
different patients start at ~40, so no threshold is perfect. Some same-patient
leakage may remain. The figshare subset has patient IDs in its original release;
matching back to it would close this gap. The honest test of generalisation is
a different dataset (BRISC).

## Results so far

| model | val accuracy | val macro-F1 | tumour sensitivity | report |
|---|---|---|---|---|
| Custom CNN v1 (from scratch) | 0.961 | 0.959 | 0.980 overall, but **~61% on non-512x512 tumour images** | [`reports/custom_cnn_v1/`](reports/custom_cnn_v1/README.md) |

The v1 model partly learned the image *source* (no-tumour images are almost all
Br35H) rather than the tumour: see the report for the three checks. Test split
not yet used.

## External test data: none trustworthy found yet

Every public 4-class "independent" dataset checked so far turns out to contain
our training images. Always run `scripts/check_overlap.py` before trusting one.

| dataset | claim | what fingerprinting found | report |
|---|---|---|---|
| BRISC 2025 | radiologist-reviewed | built from the same Kaggle dataset by design (stated in its paper) | not downloaded |
| BDNeuro-MRI | clinical, one hospital | 3,322 pixel-identical, 66% copies, plus noisy/shifted copies; labels match Kaggle's 99.95% | [`reports/bdneuro_overlap/`](reports/bdneuro_overlap/README.md) |
| PMRAM | three named hospitals | >= 56% resized Kaggle images (all pituitary); copies extend to ~57 bits | [`reports/pmram_overlap/`](reports/pmram_overlap/README.md) |

Data with assured labels and clear provenance exists for some classes
(BraTS gliomas/meningiomas, IXI healthy volunteers) but needs registration and
3D-to-2D slice extraction, and has no pituitary class.

## Inference API and web app

FastAPI serves the model; a Streamlit app calls the API (it never loads the
model itself). Both run from the repo root with the project's virtualenv:

```powershell
uvicorn api.main:app --port 8000
```
```powershell
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501 for the app, or http://localhost:8000/docs for the API.

| endpoint | what it does |
|---|---|
| `GET /health` | liveness and the loaded model's name |
| `GET /model` | model card: validation metrics, per-input-size miss rates, known limitations, disclaimer |
| `POST /predict` | multipart upload (`file`): prediction, probabilities, tumour probability, warnings; `?explain=true` adds a Grad-CAM PNG |

- **Models are folders** under `models/` (`model.pt` + `model_card.json`), made by
  `scripts/export_model.py`. Each carries its own preprocessing (size,
  normalisation, head crop), so the API always serves a model exactly as it was
  trained. Switch with `BTC_MODEL_DIR=models/<name>`.
- **Warnings come from the model card.** custom_cnn_v1 flags any input that isn't
  512x512, because that's where it misses 39% of tumours; colour images are flagged too.
- **Errors:** 413 over 10 MB (`BTC_MAX_UPLOAD_MB`), 415 not a readable image, 422 under 64 px.
- **Tests:** `python -m pytest tests -q` runs the API against the real exported model.
- The app's sample images (`app/examples/`) include a known failure, so the
  limitation is visible in the demo rather than hidden.

## Training on a GPU

Training on CPU is slow (~15 min per epoch at 224 px). Use a Kaggle notebook:
on kaggle.com, **Create → New Notebook → File → Import Notebook → Link**, paste one of

- `https://raw.githubusercontent.com/bamideletewogbade/brain-tumor-classification/main/notebooks/train_kaggle_gpu.ipynb`
  (needs internet in the notebook, which needs a phone-verified Kaggle account)
- `https://raw.githubusercontent.com/bamideletewogbade/brain-tumor-classification/main/notebooks/train_kaggle_gpu_offline.ipynb`
  (no internet needed)

then follow the setup steps at its top (add the dataset, GPU on) and Run All.

## Next

- `notebooks/01_data_exploration.ipynb` on the real data
- Milestone 3: ResNet50 and EfficientNet-B0 behind the same LightningModule, Hydra configs
- Cross-dataset test: train on Kaggle, evaluate on BRISC
