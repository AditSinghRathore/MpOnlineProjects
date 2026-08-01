# Brain Tumor MRI Classification

A 4-class transfer-learning classifier (glioma / meningioma / pituitary / no tumor) built
on the Kaggle **Brain Tumor MRI Dataset**, with full evaluation including Grad-CAM
visual explanations.

## Dataset

- Source: [`masoudnickparvar/brain-tumor-mri-dataset`](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle.
- 4 classes: `glioma`, `meningioma`, `pituitary`, `notumor`.
- Ships as pre-split `Training/` and `Testing/` folders, each containing one subfolder
  per class.
- Expected local layout:

```
data/raw/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

*(This project does not download the dataset in code — download it yourself from Kaggle
and place it at `data/raw/` as above before running anything.)*

### ⚠️ Patient-Leakage Caveat

This dataset, as distributed on Kaggle, provides **no patient/subject ID column or
metadata file** — images are organized only by class, with no way to tell which scans
came from the same underlying patient or scanning session. `src/data_loader.py` checks
for a patient/subject identifier automatically before any split happens, and will only
proceed silently if one is found.

Because none exists here, this project uses the dataset's own pre-existing
`Training`/`Testing` folder split (as provided by the dataset author) rather than
re-splitting randomly ourselves, which limits — but does not fully eliminate — the risk
of near-duplicate or same-patient slices leaking across the split. **Reported metrics
should be read with this caveat in mind**: real-world generalization is likely somewhat
lower than the numbers below suggest, since some scans across train/test may originate
from the same patient.

## Why Recall (Not Accuracy) Is the Primary Metric

For a tumor-screening task, a **false negative** (missing a real tumor) is far more
costly than a **false positive** (flagging a scan for follow-up that turns out benign).
Accuracy treats all mistakes equally and can look artificially strong on an imbalanced
dataset by simply favoring the majority class. This project therefore reports and
prioritizes **recall on each tumor-positive class** (glioma, meningioma, pituitary)
alongside full per-class precision/recall/F1 — not raw accuracy — as the metric that
actually matters for this kind of screening use case.

## Approach

1. **`src/data_loader.py`** — builds a manifest of every image with its class/split,
   checks for patient IDs, reports class distribution.
2. **`src/preprocessing.py`** — consistent resize + `[0,1]` normalization; augmentation
   (horizontal flip, small rotation, mild brightness jitter, small zoom) — deliberately
   **no color/hue jitter**, since these are grayscale MRI slices and color augmentation
   is not physically meaningful for this modality.
3. **`src/model.py`** — transfer learning on a frozen EfficientNetB0 (or MobileNetV2)
   backbone with a small dense classification head.
4. **`src/train.py`** — two-stage training (frozen head, then fine-tune top backbone
   layers at a low LR), with `EarlyStopping` and automatic class weighting when the
   training set is meaningfully imbalanced.
5. **`src/evaluate.py`** — classification report, confusion matrix, one-vs-rest
   ROC-AUC, and Grad-CAM heatmaps for correct and incorrect predictions.
6. **`notebooks/main.ipynb`** — ties everything together end to end: EDA, leakage
   check, preprocessing, training, evaluation, Grad-CAM.

## Results

> Fill in after running `notebooks/main.ipynb` end to end on your machine.

| Metric | Value |
|---|---|
| Test accuracy | *TBD* |
| Recall — glioma | *TBD* |
| Recall — meningioma | *TBD* |
| Recall — pituitary | *TBD* |
| Recall — notumor | *TBD* |
| Macro-average ROC-AUC | *TBD* |

Full per-class precision/recall/F1 and the confusion matrix are produced in Section 5 of
the notebook.

## Grad-CAM Findings

> Fill in after inspecting Section 6 of the notebook.

Grad-CAM overlays for 3 correct and 2 incorrect predictions are saved to
`outputs/figures/gradcam_examples.png`. Note here whether the highlighted regions:
- plausibly correspond to brain tissue relevant to the predicted class, or
- suggest the model is relying on artifacts (scan borders, text overlays,
  scanner-specific framing) rather than genuine tumor features — this matters more for
  trustworthiness than the raw accuracy number.

## Limitations

- **Not a diagnostic tool.** This project is a portfolio/learning exercise, not a
  medical device or clinical decision-support system, and must never be used to inform
  real diagnostic or treatment decisions.
- **No clinical validation.** The model has not been evaluated against clinical ground
  truth, has not been reviewed by radiologists, and has not been tested for
  generalization to scanners, protocols, or populations outside this dataset.
- **Small dataset.** A few thousand images across 4 classes is small by medical-imaging
  standards; performance may not generalize to real-world clinical variability (different
  scanners, sequences, patient demographics, image artifacts).
- **Possible patient leakage.** As noted above, no subject ID exists in this dataset to
  guarantee patient-level train/test separation — reported metrics may be optimistic.
- **Single dataset source.** All results are specific to this one public dataset and
  its labeling conventions; label noise or annotation inconsistencies in the source data
  directly propagate to this model.

## Project Structure

```
cancer-detection-mri/
├── README.md
├── requirements.txt
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── main.ipynb
├── data/raw/              # you provide this — see Dataset section above
└── outputs/figures/       # generated by the notebook
```

## How to Run

### 1. Get the data

Download `masoudnickparvar/brain-tumor-mri-dataset` from Kaggle yourself and place it at
`data/raw/` so it matches the layout shown in the Dataset section above (you already have
this — `Testing/` and `Training/` folders with class subfolders inside).

### 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the notebook

```bash
jupyter notebook notebooks/main.ipynb
```

Run all cells top to bottom (**Kernel → Restart & Run All**). The first run will
download ImageNet-pretrained EfficientNetB0 weights via Keras (requires internet, one
time, cached locally afterward) — no dataset download happens in code.

### 4. Or use the `src/` modules directly

```python
import sys; sys.path.append("src")

from data_loader import build_manifest
from preprocessing import load_dataset_arrays, IMAGE_SIZE
from train import train_model
from evaluate import get_predictions, print_classification_report

manifest = build_manifest("data/raw")
train_df = manifest.df[manifest.df["split"] == "Training"]
test_df = manifest.df[manifest.df["split"] == "Testing"]

X_train, y_train = load_dataset_arrays(train_df, manifest.class_names, IMAGE_SIZE)
X_test, y_test = load_dataset_arrays(test_df, manifest.class_names, IMAGE_SIZE)

# see notebooks/main.ipynb for the full flow including a validation split,
# training, and evaluation with Grad-CAM
```

### Expected runtime

CPU: roughly 10-25 minutes total depending on machine and dataset size. GPU: a few
minutes.
