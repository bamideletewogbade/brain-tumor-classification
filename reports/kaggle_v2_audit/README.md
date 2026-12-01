# Duplicate audit: `data/raw/kaggle`

7200 labelled images scanned, 0 unreadable.

| label | Testing | Training |
|---|---|---|
| glioma | 400 | 1400 |
| meningioma | 400 | 1400 |
| no_tumor | 400 | 1400 |
| pituitary | 400 | 1400 |

## Exact duplicates

- **Byte-identical files:** 153 sets covering 340 images, so 187 redundant copies
- **Pixel-identical images:** 277 sets covering 599 images, so 322 redundant copies
- **Pixel-identical sets present in more than one top-level folder** (e.g. Training and Testing): 111
- **Pixel-identical sets with conflicting labels:** 0
- **Redundant copies by class:** {'glioma': 21, 'meningioma': 116, 'no_tumor': 143, 'pituitary': 42}

## Near duplicates by threshold

Hamming distance between 16x16 difference hashes (256 bits). Groups are connected components: A~B and B~C puts A, B, C together.

| threshold | groups (size>1) | images in them | largest group | mixed-label groups | groups spanning folders |
|---|---|---|---|---|---|
| 3 | 536 | 1470 | 22 | 1 | 270 |
| 8 | 529 | 1740 | 23 | 2 | 286 |
| 16 | 512 | 1940 | 33 | 2 | 296 |
| 20 | 573 | 2168 | 33 | 2 | 320 |
| 24 | 711 | 2571 | 57 | 3 | 376 |
| 28 | 867 | 3143 | 57 | 3 | 450 |
| 32 | 1057 | 3892 | 57 | 9 | 530 |
| 36 | 1113 | 4531 | 57 | 17 | 578 |
| 40 | 1089 | 5137 | 373 | 15 | 578 |

## Groups mixing labels at threshold 32

Either label noise (same scan, two labels) or chaining through similar-looking images. Check `mixed_labels.png` before excluding anything.

- group of 3: glioma x1, meningioma x2
    - `Testing/glioma/Te-gl_160.jpg` (glioma)
- group of 7: glioma x1, meningioma x6
    - `Testing/glioma/Te-gl_68.jpg` (glioma)
- group of 3: meningioma x2, glioma x1
    - `Training/glioma/Tr-gl_88.jpg` (glioma)
- group of 3: meningioma x1, pituitary x2
    - `Testing/meningioma/Te-aug-me_35.jpg` (meningioma)
- group of 2: glioma x1, meningioma x1
    - `Training/meningioma/Tr-me_591.jpg` (meningioma)
- group of 5: glioma x3, meningioma x2
    - `Training/meningioma/Tr-me_151.jpg` (meningioma)
    - `Training/meningioma/Tr-me_704.jpg` (meningioma)
- group of 2: glioma x1, meningioma x1
    - `Training/meningioma/Tr-me_584.jpg` (meningioma)
- group of 3: glioma x1, meningioma x2
    - `Training/glioma/Tr-gl_987.jpg` (glioma)
- group of 5: meningioma x3, pituitary x2
    - `Training/pituitary/Tr-pi_1133.jpg` (pituitary)
    - `Training/pituitary/Tr-pi_1320.jpg` (pituitary)

![mixed-label groups](mixed_labels.png)

## Nearest-neighbour pairs by distance

Each row samples three images from a distance band, next to their nearest neighbour. Use it to judge where 'same image / same patient' ends.

![pairs by distance](pairs_by_distance.png)

---
Thumbnails are from the "Brain Tumor MRI Dataset" v2 by Masoud Nickparvar (Kaggle), licensed CC BY 4.0, itself compiled from the figshare, SARTAJ and Br35H datasets. Resized and arranged here for the audit.