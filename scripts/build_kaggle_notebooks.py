"""Generate the Kaggle training notebooks from the repo's real source files.

    python scripts/build_kaggle_notebooks.py

Writes two notebooks:
  notebooks/train_kaggle_gpu.ipynb          clones the repo (needs Kaggle internet,
                                             i.e. a phone-verified account)
  notebooks/train_kaggle_gpu_offline.ipynb  no internet needed: the source files are
                                             written out with %%writefile and the
                                             committed splits are embedded

Rerun this after changing anything under src/ or data/splits/kaggle/, so the
offline notebook never drifts from the repo.
"""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/bamideletewogbade/brain-tumor-classification"
SPLITS_DIR = ROOT / "data" / "splits" / "kaggle"
SOURCE_FILES = [
    "src/data/preprocess.py",
    "src/data/dataset.py",
    "src/models/custom_cnn.py",
    "src/evaluation/metrics.py",
    "src/evaluation/evaluate.py",
    "src/evaluation/shortcut_analysis.py",
    "src/explainability/gradcam.py",
    "src/training/vanilla_train.py",
    "src/training/lit_module.py",
    "src/training/lit_train.py",
]


class Notebook:
    def __init__(self):
        self.cells = []

    def md(self, text: str):
        self.cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(text)})

    def code(self, text: str):
        self.cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                           "source": _lines(text)})

    def save(self, path: Path, internet: bool):
        nb = {
            "cells": self.cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
                "kaggle": {"accelerator": "gpu", "isInternetEnabled": internet},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(ROOT)} ({len(self.cells)} cells, {path.stat().st_size // 1024} KB)")


def _lines(text: str) -> list[str]:
    return text.strip("\n").splitlines(keepends=True)


# --------------------------------------------------------------------------- shared cells

def gpu_check(nb: Notebook):
    nb.code("""
!nvidia-smi -L
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No GPU: set Session options -> Accelerator -> GPU"
""")


def find_dataset(nb: Notebook):
    nb.code("""
from pathlib import Path
roots = [p.parent for p in Path("/kaggle/input").rglob("Training") if (p.parent / "Testing").is_dir()]
assert roots, "Dataset not found: add 'Brain Tumor MRI Dataset' (Masoud Nickparvar) as an input"
RAW = roots[0]
print("dataset root:", RAW)
""")


def config(nb: Notebook):
    nb.md("## Configure")
    nb.code("""
import os
EPOCHS = 40          # Lightning stops early (patience 10); the vanilla loop runs all epochs
BATCH = 64
LR = 1e-3
IMAGE_SIZE = 224
WORKERS = min(4, os.cpu_count())
SPLITS = "data/splits/kaggle"
OUT = Path("/kaggle/working/experiments/" + ("lit_cnn_224" if USE_LIGHTNING else "vanilla_cnn_224"))
print("output:", OUT)
""")


def train(nb: Notebook):
    nb.md("""
## Train

Class weights are on: after cleaning, no-tumour has 1,056 images against 1,776 glioma.
The best checkpoint is chosen on validation macro-F1.
""")
    nb.code("""
if USE_LIGHTNING:
    !python -m src.training.lit_train --splits {SPLITS} --raw-root "{RAW}" \\
        --epochs {EPOCHS} --batch-size {BATCH} --lr {LR} --image-size {IMAGE_SIZE} \\
        --num-workers {WORKERS} --class-weights --patience 10 --out {OUT}
else:
    !python -m src.training.vanilla_train --splits {SPLITS} --raw-root "{RAW}" \\
        --epochs {EPOCHS} --batch-size {BATCH} --lr {LR} --image-size {IMAGE_SIZE} \\
        --num-workers {WORKERS} --class-weights --out {OUT}
""")


def curves(nb: Notebook):
    nb.md("## Training curves")
    nb.code("""
import json
import matplotlib.pyplot as plt
import pandas as pd

if USE_LIGHTNING:
    log = sorted(OUT.glob("logs/version_*/metrics.csv"))[-1]
    m = pd.read_csv(log).groupby("epoch").mean(numeric_only=True)
    m = m.rename(columns={"train/loss": "train_loss", "val/loss": "val_loss", "train/acc": "train_acc",
                          "val/acc": "val_acc", "val/macro_f1": "val_macro_f1"})
else:
    m = pd.DataFrame(json.loads((OUT / "history.json").read_text())).set_index("epoch")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(m.index, m["train_loss"], label="train")
ax[0].plot(m.index, m["val_loss"], label="val")
ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(m.index, m["train_acc"], label="train acc")
ax[1].plot(m.index, m["val_acc"], label="val acc")
ax[1].plot(m.index, m["val_macro_f1"], label="val macro-F1")
ax[1].set_title("accuracy / F1"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT / "curves.png", dpi=120); plt.show()
best = m["val_macro_f1"].idxmax()
print(f"best epoch {best}: val macro-F1 {m.loc[best, 'val_macro_f1']:.4f}, val acc {m.loc[best, 'val_acc']:.4f}")
""")


def evaluate_and_rest(nb: Notebook):
    nb.md("## Evaluate the best checkpoint on validation")
    nb.code("""
from IPython.display import Image as Show, display

CKPT = sorted((OUT / "checkpoints").glob("best-*.ckpt"))[-1] if USE_LIGHTNING else OUT / "best.pt"
print("checkpoint:", CKPT)
!python -m src.evaluation.evaluate --checkpoint "{CKPT}" --splits {SPLITS} --raw-root "{RAW}" \\
    --split val --image-size {IMAGE_SIZE} --num-workers {WORKERS} --out {OUT}/eval_val
display(Show(filename=str(OUT / "eval_val" / "confusion_matrix.png"), width=420))
""")
    nb.md("""
## Look at the mistakes

The most confident wrong answers are the most informative: label noise,
a confusing image, or the model latching onto the wrong thing (Grad-CAM, Milestone 4).
""")
    nb.code("""
from PIL import Image

preds = pd.read_csv(OUT / "eval_val" / "predictions.csv")
wrong = preds[preds["true"] != preds["pred"]].sort_values("confidence", ascending=False).head(12)
fig, axes = plt.subplots(2, 6, figsize=(16, 6))
for ax, (_, r) in zip(axes.flat, wrong.iterrows()):
    ax.imshow(Image.open(RAW / r["path"]).convert("L"), cmap="gray")
    ax.set_title(f"true {r['true']}\\npred {r['pred']} ({r['confidence']:.0%})", fontsize=9)
    ax.set_xlabel(r["path"].split("/")[-1], fontsize=7); ax.set_xticks([]); ax.set_yticks([])
for ax in axes.flat[len(wrong):]:
    ax.axis("off")
plt.tight_layout(); plt.show()
""")
    nb.md("""
## Is it detecting tumours, or the image source?

In this dataset almost all no-tumour images come from one source (Br35H, small
images) and almost all tumour images from another (figshare, 512x512). The first
model learned that: see `reports/custom_cnn_v1/` in the repo. These two analyses
measure it for whatever model you just trained.
""")
    nb.code("""
!python -m src.evaluation.shortcut_analysis --checkpoint "{CKPT}" --splits {SPLITS} --raw-root "{RAW}" \\
    --predictions {OUT}/eval_val/predictions.csv --image-size {IMAGE_SIZE} --out {OUT}/shortcut
!python -m src.explainability.gradcam --checkpoint "{CKPT}" --splits {SPLITS} --raw-root "{RAW}" \\
    --predictions {OUT}/eval_val/predictions.csv --image-size {IMAGE_SIZE} --out {OUT}/gradcam
display(Show(filename=str(OUT / "gradcam" / "gradcam_gallery.png"), width=900))
""")
    nb.md("""
## Test set: run once, when you are done changing things

Every look at the test set and every change made in response to it turns the
test set into a second validation set. Flip this to `True` only for the final number.
""")
    nb.code("""
RUN_TEST = False
if RUN_TEST:
    !python -m src.evaluation.evaluate --checkpoint "{CKPT}" --splits {SPLITS} --raw-root "{RAW}" \\
        --split test --image-size {IMAGE_SIZE} --num-workers {WORKERS} --out {OUT}/eval_test
    display(Show(filename=str(OUT / "eval_test" / "confusion_matrix.png"), width=420))
else:
    print("test split untouched")
""")
    nb.md("""
## Save the results

Download `results.zip` from the **Output** panel (or *Save Version* so the
outputs persist). It holds the checkpoint, logs, curves, metrics and per-image predictions.
""")
    nb.code("""
import shutil
shutil.make_archive("/kaggle/working/results", "zip", OUT)
print("wrote /kaggle/working/results.zip")
""")


# --------------------------------------------------------------------------- online

def build_online() -> Notebook:
    nb = Notebook()
    nb.md(f"""
# Brain tumour MRI: train the custom CNN on a Kaggle GPU

Runs the code from [brain-tumor-classification]({REPO_URL})
on the cleaned, leakage-aware splits committed in that repo.

**Before you run, in the notebook's right-hand panel:**
1. **Input → Add Input** → search *Brain Tumor MRI Dataset* by Masoud Nickparvar → add it.
2. **Session options → Accelerator → GPU T4 x2** (or P100).
3. **Session options → Internet → On** (needs a phone-verified Kaggle account;
   without one, use `train_kaggle_gpu_offline.ipynb` instead).

Then **Run All**. Training takes roughly 15–30 minutes. The test split is not touched unless you flip `RUN_TEST`.
""")
    gpu_check(nb)
    nb.md("## Get the code")
    nb.code(f"""
import os
os.chdir("/kaggle/working")
if not os.path.exists("brain-tumor-classification"):
    !git clone -q {REPO_URL}.git
%cd /kaggle/working/brain-tumor-classification
!git pull -q
!git log --oneline -1
!pip install -q "lightning>=2.3" "torchmetrics>=1.4"
USE_LIGHTNING = True
""")
    nb.md("""
## Find the dataset and check it is the version our splits were built from

`splits.csv` stores a pixel fingerprint for every image. If Kaggle ever ships a
different version, this fails loudly instead of training on mismatched files.
""")
    find_dataset(nb)
    nb.code("""
import hashlib
import pandas as pd
from PIL import Image

df = pd.read_csv("data/splits/kaggle/splits.csv")
missing = [p for p in df["path"] if not (RAW / p).exists()]
assert not missing, f"{len(missing)} split images missing, e.g. {missing[:3]}"

def pixel_md5(path):
    with Image.open(path) as im:
        return hashlib.md5(im.convert("L").tobytes() + f"{im.size}".encode()).hexdigest()

sample = df.sample(300, random_state=0)
bad = sum(pixel_md5(RAW / p) != h for p, h in zip(sample["path"], sample["pixel_md5"]))
assert bad == 0, f"{bad}/300 images differ from the version the splits were built on"
print(f"OK: all {len(df)} images present, 300/300 fingerprints match")
print(pd.crosstab(df["label"], df["split"]))
""")
    config(nb)
    train(nb)
    curves(nb)
    evaluate_and_rest(nb)
    return nb


# --------------------------------------------------------------------------- offline

def embedded_splits() -> tuple[str, dict, dict]:
    import pandas as pd

    df = pd.read_csv(SPLITS_DIR / "splits.csv")
    slim = df[["path", "label", "label_idx", "split"]].to_csv(index=False).encode()
    blob = base64.b64encode(gzip.compress(slim, mtime=0)).decode()
    stats = json.loads((SPLITS_DIR / "stats.json").read_text())
    sample = df.sample(300, random_state=0)
    fingerprints = dict(zip(sample["path"], sample["pixel_md5"]))
    return blob, stats, fingerprints


def build_offline() -> Notebook:
    nb = Notebook()
    nb.md(f"""
# Brain tumour MRI: train the custom CNN on a Kaggle GPU (offline)

The no-internet version of `train_kaggle_gpu.ipynb`. The project's source files
are written out below with `%%writefile`, and the cleaned, leakage-aware splits
from the repo are embedded, so nothing is downloaded. Generated from
[brain-tumor-classification]({REPO_URL}) by `scripts/build_kaggle_notebooks.py`:
edit the repo, not these cells.

**Before you run, in the notebook's right-hand panel:**
1. **Input → Add Input** → search *Brain Tumor MRI Dataset* by Masoud Nickparvar → add it.
2. **Session options → Accelerator → GPU T4 x2** (or P100).

Then **Run All**. Training takes roughly 15–30 minutes. The test split is not touched unless you flip `RUN_TEST`.
""")
    gpu_check(nb)

    nb.md("## Write the project's source files")
    nb.code("""
import os
os.makedirs("/kaggle/working/btc", exist_ok=True)
os.chdir("/kaggle/working/btc")
for d in ("src/data", "src/models", "src/evaluation", "src/training", "src/explainability", "data/splits/kaggle"):
    os.makedirs(d, exist_ok=True)
for pkg in ("src", "src/data", "src/models", "src/evaluation", "src/training", "src/explainability"):
    open(f"{pkg}/__init__.py", "a").close()
print(os.getcwd())
""")
    for rel in SOURCE_FILES:
        source = (ROOT / rel).read_text(encoding="utf-8")
        nb.code(f"%%writefile {rel}\n{source}")

    blob, stats, fingerprints = embedded_splits()
    nb.md(f"""
## Load the committed splits

{stats['n_images']} images after cleaning (from {stats['n_scanned']}): exact and near
copies, augmented images and label conflicts removed, then grouped at
{stats['threshold']} bits so no duplicate group crosses train/val/test. The full
audit is in the repo under `reports/kaggle_v2_audit/`.
""")
    nb.code(f"""
import base64, gzip, io, json
import pandas as pd

SPLITS_GZ_B64 = "{blob}"
STATS = json.loads({json.dumps(json.dumps(stats))})
FINGERPRINTS = json.loads({json.dumps(json.dumps(fingerprints))})

df = pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(SPLITS_GZ_B64))))
df.to_csv("data/splits/kaggle/splits.csv", index=False)
with open("data/splits/kaggle/stats.json", "w") as f:
    json.dump(STATS, f, indent=2)
assert len(df) == STATS["n_images"]
print(pd.crosstab(df["label"], df["split"]))
""")

    nb.md("""
## Find the dataset and check it is the version our splits were built from

Every split image must exist, and 300 sampled images must match their pixel
fingerprints. If Kaggle ever ships a different version, this fails loudly.
""")
    find_dataset(nb)
    nb.code("""
import hashlib
from PIL import Image

missing = [p for p in df["path"] if not (RAW / p).exists()]
assert not missing, f"{len(missing)} split images missing, e.g. {missing[:3]}"

def pixel_md5(path):
    with Image.open(path) as im:
        return hashlib.md5(im.convert("L").tobytes() + f"{im.size}".encode()).hexdigest()

bad = [p for p, h in FINGERPRINTS.items() if pixel_md5(RAW / p) != h]
assert not bad, f"{len(bad)}/300 images differ from the version the splits were built on"
print(f"OK: all {len(df)} images present, {len(FINGERPRINTS)}/{len(FINGERPRINTS)} fingerprints match")
""")

    nb.md("""
## Lightning available?

Without internet we can't `pip install`. If Kaggle's image has Lightning we use
it; otherwise the hand-written PyTorch loop trains the same model.
""")
    nb.code("""
try:
    import lightning, torchmetrics
    USE_LIGHTNING = True
    print("lightning", lightning.__version__, "| torchmetrics", torchmetrics.__version__)
except ImportError as e:
    USE_LIGHTNING = False
    print("Lightning not available (", e, "): using the vanilla PyTorch loop")
""")
    config(nb)
    train(nb)
    curves(nb)
    evaluate_and_rest(nb)
    return nb


if __name__ == "__main__":
    build_online().save(ROOT / "notebooks" / "train_kaggle_gpu.ipynb", internet=True)
    build_offline().save(ROOT / "notebooks" / "train_kaggle_gpu_offline.ipynb", internet=False)
