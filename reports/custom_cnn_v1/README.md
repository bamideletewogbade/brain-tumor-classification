# Custom CNN v1: 96% on validation, and a source shortcut underneath

**Run:** `BrainTumorCNN` (4 conv blocks, 1.2M parameters) trained from scratch with
the hand-written loop (`src/training/vanilla_train.py`), via
`notebooks/train_kaggle_gpu_offline.ipynb` on a Kaggle T4. 40 epochs, batch 64,
AdamW lr 1e-3 with cosine decay, weight decay 1e-4, dropout 0.3, class-weighted
loss, 224 px grayscale. Data: the cleaned Kaggle v2 splits in `data/splits/kaggle/`.
Best epoch 39 (chosen on validation macro-F1). **The test split has not been used.**

## Headline: validation (867 images)

| | precision | recall | specificity | F1 | n |
|---|---|---|---|---|---|
| glioma | 0.984 | 0.957 | 0.993 | 0.970 | 253 |
| meningioma | 0.930 | 0.939 | 0.977 | 0.934 | 212 |
| pituitary | 0.996 | 0.964 | 0.998 | 0.980 | 251 |
| no tumour | 0.915 | 0.993 | 0.980 | 0.952 | 151 |

Accuracy **0.961**, macro-F1 **0.959**, tumour-detection sensitivity **0.980**
(14 of 716 tumours called "no tumour").

![training curves](curves.png) ![confusion matrix](confusion_matrix.png)

Training and validation loss fall together; no overfitting. Validation swings
early on and settles as the learning rate decays.

## The problem: the model partly learned *where an image came from*

In this dataset, 98.5% of no-tumour images come from Br35H (small images of
varied size) while 91-97% of each tumour class is 512x512 (mostly figshare). So
"looks like a Br35H image" predicts "no tumour" almost perfectly. Three
independent checks say the model uses that cue.

### 1. Performance splits by source (image size as the proxy)

| | tumours called "no tumour" | 95% CI |
|---|---|---|
| 512x512 tumour images | 1 / 683 = **0.1%** | 0.0-0.8% |
| other-size tumour images | 13 / 33 = **39.4%** | 24.7-56.3% |

Recall on other-size tumours: glioma 1/5, meningioma 10/20, pituitary 5/8.
The headline 98% sensitivity hides this because 95% of tumour images are 512x512.
On its own this could mean those images are simply harder, which is why test 2 exists.

### 2. Intervention: same anatomy, different acquisition style

667 validation tumour images that are 512x512 and correctly classified, re-scored
after changing only resolution and/or JPEG quality:

| condition | called "no tumour" | still correct |
|---|---|---|
| unchanged | 0.0% | 100.0% |
| JPEG q75 only (control) | 0.0% | 100.0% |
| downscale to 225 px | 1.6% | **91.8%** |
| downscale to 225 px + JPEG q75 | 3.9% | 85.9% |
| downscale to 160 px + JPEG q60 | 11.8% | 60.6% |

The 225 px row is the telling one. The model already sees every image at 224 px,
so shrinking a 512 px image to 225 px first removes almost nothing it could use,
yet **8.2% of correct answers change**. A model reading anatomy should be
indifferent; one keyed to source-specific sharpness and texture is not. (The 160 px
row mixes in genuine information loss: 73 of its 79 flips are small pituitary
tumours, so read it as an upper bound.)

### 3. Grad-CAM: where the evidence comes from

![Grad-CAM gallery](gradcam_gallery.png)

Rows: missed tumours, other-size tumours correct, 512x512 tumours correct, no tumour correct.

- **Missed tumours:** heat sits on the skull rim, image corners and empty
  background, not on the lesion, even where a mass is plainly visible
  (Te-me_121, Te-me_262, Te-me_266, Te-me_274). Several share a hotspot in the
  bottom-right corner: a frame artefact, not anatomy.
- **No tumour, correct:** evidence concentrates on the skull rim and edges.
- **Other-size tumours, correct:** heat lands on the lesion. The model can do the
  right thing when the source cue doesn't override it.

Share of heat outside the head, normalised by how much of the frame is background
(1.0 = spread like noise, lower = focused on the head):

| population | n | heat outside head | background area | heat / area (median) |
|---|---|---|---|---|
| correct tumours, 512x512 | 667 | 0.173 | 0.425 | **0.36** |
| correct tumours, other size | 16 | 0.093 | 0.270 | **0.24** |
| correct no tumour | 150 | 0.241 | 0.370 | **0.62** |
| missed tumours | 14 | 0.209 | 0.294 | **0.65** |

"No tumour" decisions lean on the background about 1.7x more than tumour
decisions, and the missed tumours look like "no tumour" decisions.

## What this means

- **96% is real on this split but overstates the model.** It reflects a dataset
  in which source and label are almost the same variable. On tumour images that
  don't look like figshare, it misses roughly 4 in 10 (wide interval: n=33).
- **Caveats.** Image size is a proxy for source, not a label. The other-size
  group is small. Grad-CAM shows where evidence is, not why. The conclusion rests
  on three independent checks agreeing, not on any one of them.
- **Not a diagnostic tool**, and this is exactly why such models need per-source
  evaluation and external validation before anyone trusts a headline number.

## Next experiments

1. **Remove the cue:** crop each image to the head (the dataset author's
   suggested margin removal), then resize, so framing and borders stop differing by source.
2. **Make style uninformative:** train-time augmentation with random
   downscale/upscale, blur and JPEG re-encoding, so sharpness can't separate classes.
3. **Re-measure** with the same three checks (`src/evaluation/shortcut_analysis.py`,
   `src/explainability/gradcam.py`); success = the other-size miss rate and the
   225 px flip rate fall without the headline collapsing.
4. **External test** on BRISC, a dataset the model has never seen.

---
Images are from the "Brain Tumor MRI Dataset" v2 by Masoud Nickparvar (Kaggle),
CC BY 4.0, compiled from figshare, SARTAJ and Br35H. Shown here resized with heatmaps.
