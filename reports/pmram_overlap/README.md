# PMRAM is not an external test set for this project

**Candidate:** "PMRAM: Bangladeshi Brain Cancer - MRI Dataset" (Mendeley Data,
`m7w55sw88b` v1, CC BY 4.0). Described as 1,600 raw images (400 per class)
"collected from different hospitals around Bangladesh" (Ibn Sina Medical
College, Dhaka Medical College & Hospital, Cumilla Medical College), resized to
512x512. Labelling method not described. We checked only `Raw Data.zip` (36 MB):
the augmented set is derived from it.

**Check:** `scripts/check_overlap.py` against all 7,200 Kaggle v2 images.

## Findings

The raw folder holds **1,505** images, not 1,600 (glioma 373, meningioma 363,
normal 396, pituitary 373).

| nearest Kaggle image | glioma | meningioma | no tumour | pituitary | total |
|---|---|---|---|---|---|
| <= 7 bits (copies) | 206 | 1 | 258 | **373** | **838 (56%)** |
| 8-31 bits | 2 | 16 | 30 | 0 | 48 |
| 32-47 bits | 3 | 16 | 13 | 0 | 32 |
| >= 48 bits | 162 | 330 | 95 | 0 | 587 |

- **Every pituitary image is a Kaggle image.** Over half the dataset is Kaggle
  images resized to 512x512 (only 2 are pixel-identical, because of the resize).
- **Labels were inherited:** the 838 copies carry exactly the Kaggle label (100%).
- **"Distinct" is not distinct.** Resizing to a fixed 512x512 stretches images
  that weren't square, which inflates hash distance. Pairs 35-59 bits apart are
  still the same scans (e.g. `M_363` = `Te-me_116`, `M_180` = `Te-me_251`,
  `normal (297)` = `Tr-no_681`). The 56% is a lower bound, and no subset can be
  certified independent.

![closest pairs](closest_pairs.png)

## Conclusion

Not usable as external data: much of it is our training data under new names,
and the provenance claim does not hold for at least 56% of it.

---
Images: PMRAM (Mendeley Data, CC BY 4.0) and "Brain Tumor MRI Dataset" v2 by
Masoud Nickparvar (Kaggle, CC BY 4.0). Resized for comparison.
