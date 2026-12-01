# Example images

Five images from **our validation split** (`data/splits/kaggle/splits.csv`), used
as one-click samples in the Streamlit app and as fixtures in `tests/test_api.py`.
None were used to train the model. (Some sit in the dataset's own `Training/`
folder; we re-split the dataset, see the main README.)

| file | source image | label | what it shows |
|---|---|---|---|
| `glioma_512.jpg` | `Training/glioma/Tr-gl_55.jpg` | glioma | correctly classified |
| `meningioma_512.jpg` | `Training/meningioma/Tr-me_218.jpg` | meningioma | correctly classified |
| `pituitary_512.jpg` | `Training/pituitary/Tr-pi_835.jpg` | pituitary | correctly classified |
| `no_tumor.jpg` | `Training/notumor/Tr-no_1131.jpg` | no tumour | correctly classified |
| `meningioma_small_missed.jpg` | `Testing/meningioma/Te-me_274.jpg` | meningioma | **custom_cnn_v1 calls this "no tumour"**: the source shortcut described in `reports/custom_cnn_v1/` |

Images are from the "Brain Tumor MRI Dataset" v2 by Masoud Nickparvar (Kaggle),
licensed CC BY 4.0, compiled from the figshare, SARTAJ and Br35H datasets.
Unmodified copies.
