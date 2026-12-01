# BDNeuro-MRI is not an external test set for this project

**Candidate:** "BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for
Four-Class Deep Learning Classification" (Mendeley Data, `zwr4ntf94j` v9,
CC BY 4.0). Described as 5,941 contrast-enhanced T1 images "sourced from Epic &
CSCR Hospital, Bangladesh", de-duplicated, and used as an external validation
set in at least one 2026 benchmark.

**Check:** `scripts/check_overlap.py` fingerprinted every BDNeuro image against
all 7,200 images of the Kaggle "Brain Tumor MRI Dataset" v2 we train on (before
our cleaning), using 256-bit difference hashes and pixel MD5.

## Findings

| | count | share |
|---|---|---|
| pixel-identical to a Kaggle image | 3,322 | 55.9% |
| nearest Kaggle image within 7 bits (copies, incl. resized) | 3,919 | 66.0% |
| within 20 bits | 4,204 | 70.8% |
| clearly distinct (>= 64 bits) | 1,037 | 17.5% |

- **Labels were inherited, not assigned independently.** Among the 3,919 copies,
  the BDNeuro label equals the Kaggle label for 99.95% (2 disagree). So the copies
  carry Kaggle's labels, not independent hospital labels.
- **Altered copies too.** Pairs 20-36 bits apart are the same scan with added
  noise, shifts or zoom (e.g. `meningioma_train_00209` = `Tr-me_243` + noise,
  `glioma_val_00116` = `Tr-gl_399` + noise). Hashes can't undo heavier changes,
  so even the "distinct" remainder, 943 of 1,037 resized to 224x224, can't be
  assumed to be new scans.
- **Documentation is a template.** The bundled README still reads
  `[FILL IN — e.g. CC BY-NC 4.0]` and `[add full attribution / consent statement here]`.
- Copies are spread evenly over its train/val/test splits (69-72% within 20 bits),
  so its own test split is contaminated too.

![closest pairs](closest_pairs.png)

Rows sample pairs at increasing distance: BDNeuro image (left) next to its
nearest Kaggle image (right).

## Conclusion

Testing a model trained on the Kaggle data against BDNeuro-MRI mostly re-tests
it on training images and would overstate generalisation. We don't use it.
Same lesson as BRISC 2025 (built from the Kaggle set by design): verify
independence by fingerprinting, never from a dataset's description.

---
Images: BDNeuro-MRI (Mendeley Data, CC BY 4.0) and "Brain Tumor MRI Dataset" v2 by
Masoud Nickparvar (Kaggle, CC BY 4.0). Resized for comparison.
