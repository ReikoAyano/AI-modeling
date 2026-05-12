# DyslexiaLens — Model Training Track

My contributions to the DyslexiaLens capstone, focused on the dyslexia-handwriting CNN that powers the inference service. The teammate's branch (`dicoding-capstone.ipynb` / `dicoding-capstone-Finished.ipynb`) trains a regression model in Kaggle; this branch trains a classification model that the rest of the repo (`inference.py`, `gradcam.py`, `api.py`) is built around.

## Repo layout (this branch)

```
colab/
  DyslexiaPrototype.ipynb        v1.0  — initial 28×28 pipeline
  DyslexiaPrototype 1.1.ipynb    v1.1  — Colab packaging tweaks
  DyslexiaPrototype 1.2.ipynb    v1.2  — checkpoint export hardening
  DyslexiaPrototype 1.3.ipynb    v1.3  — BatchNorm + L2, ablation, threshold sweep
  DyslexiaPrototype 1.4.ipynb    v1.4  — Kaggle / EMNIST port + EDA + cleaning

dyslexia_components.py           AdaptiveContrastNorm, BinaryFocalLoss, F1ScoreBinary, TrainingMonitor
inference.py                     model load + single-image prediction
gradcam.py                       Grad-CAM heatmap for the `last_conv` activation
api.py                           FastAPI wrapper
service/                         config + boot helpers
dicoding-capstone.ipynb          teammate's notebook (Kaggle, regression)
dicoding-capstone-Finished.ipynb teammate's finalised notebook
```

## What I built

### Custom Keras components (`dyslexia_components.py`)

All registered under `package="dyslexia"` so the saved `.keras` artefact reloads cleanly in `inference.py`.

- `AdaptiveContrastNorm` — per-image spatial contrast normalisation with a learnable affine; helps absorb pen-stroke / lighting variance before the first Conv.
- `BinaryFocalLoss(gamma, alpha, label_smoothing)` — focal loss for the sigmoid head; alternative to class-weighted BCE for imbalance.
- `F1ScoreBinary` — F1 metric that handles the `(batch, 1)` sigmoid output shape (Keras' built-in `F1Score` expects one-hot).
- `TrainingMonitor` — callback for per-epoch logging and history dumps.

### Notebook progression

| Version | Headline change |
|---------|-----------------|
| v1.0    | Functional CNN @ 28×28×1, `AdaptiveContrastNorm`, `BinaryFocalLoss`, TensorBoard logging, `.keras` export. |
| v1.1 / v1.2 | Colab path handling, checkpoint export cleanups, smoke-test history dump (`logs/smoke_history.json`). |
| v1.3    | BatchNorm after every Conv2D, `L2(1e-4)` on dense layers, `val_auc`-monitored checkpoints, light aug (`RandomRotation(0.05)` + `RandomTranslation(0.08, 0.08)`), **automated 2×2 ablation** over `(AdaptiveContrastNorm × BinaryFocalLoss)`, **MAE-minimising threshold sweep**, **reliability diagram + ECE**. |
| v1.4    | Kaggle / EMNIST drop-in: inlined custom components, EDA cells (split sizes, target distribution, severity histogram), sample inspection + cleaning of `severity == 0 & target_class == 1` mislabels, CSV-driven Train/Val/Test splits. |

### Inference + serving

- `inference.py` loads the v1.x `.keras` artefact with `custom_objects=CUSTOM_OBJECTS`, decodes/resizes to 28×28×1 grayscale, and returns `P(dyslexia)`.
- `gradcam.py` finds the layer named `last_conv` (preserved across every v1.x architecture revision) and produces the heatmap.
- `api.py` exposes a small FastAPI endpoint for the front-end.

## My notebook (v1.4) vs the teammate's notebook

Both notebooks ingest the same `Dataset_Dyslexia_EMNIST.csv` and run on Kaggle (`/kaggle/input/datasets/adhyatmaaaa/gambo-emnist`). The pipelines downstream are different:

| Aspect | `colab/DyslexiaPrototype 1.4.ipynb` (mine) | `dicoding-capstone.ipynb` (teammate) |
|---|---|---|
| **Task framing** | Binary classification — predicts `target_class` (Normal / Corrected). | Regression — predicts `severity_score` directly. |
| **Loss** | `BinaryCrossentropy` (+ `class_weight`) **or** `BinaryFocalLoss(γ=2, α=0.5)` (ablation switch). | `MSE`. |
| **Output head** | `Dense(1, activation="sigmoid")` → probability in `[0, 1]`. | `Dense(1, activation="relu")` → unbounded severity estimate. |
| **Splits used** | Uses the CSV's own `split` column (Train / Validation / Test). Validation rows physically live under `Train/` on disk; the path resolver accounts for that. | Drops the `Validation` rows entirely, then re-splits with `train_test_split` (test 1 %, val 20 %) stratified on `severity_score`. |
| **Label cleaning** | Drops `severity == 0 & target_class == 1` rows (carried over from the teammate's diagnostic) and re-plots the cleaned distribution. | Same diagnostic and same drop (`dfrm = …`). |
| **Image format** | 28 × 28 grayscale PNG, `channels=1`, normalised to `[0, 1]`. | 128 × 128 RGB JPEG decode, normalised to `[0, 1]`. |
| **Augmentation** | `RandomRotation(0.05)` + `RandomTranslation(0.08, 0.08)` inside the model graph. | None. |
| **Architecture** | Functional API: 3 stages of `[Conv2D(use_bias=False) → BatchNorm → ReLU] × 2 → MaxPool` (32 / 64 / 128) → GAP → Dropout → Dense(64, L2) → Dropout → Dense(1, sigmoid, L2). Last ReLU named `last_conv` for Grad-CAM. | `Sequential`: Conv2D(256, gelu) → Conv2D(128, gelu, Dropout 0.2) → Conv2D(64, relu, AvgPool) → GAP → Dense(32, relu, Dropout 0.5) → Dense(1, relu). `mish` registered but unused. |
| **Custom components** | `AdaptiveContrastNorm` (optional via switch), `BinaryFocalLoss`, `F1ScoreBinary` — all inlined in the notebook and registered under `package="dyslexia"`. | None — registers a `mish` custom activation but the model uses `gelu`/`relu`. |
| **Imbalance handling** | Ablation switch: class-weighted BCE *vs* focal loss. | Implicit (regression on a continuous severity score). |
| **Optimizer** | `Adam(1e-3)`. | `AdamW`. |
| **Epochs** | 12 × 4 ablation configs, `EarlyStopping(monitor="val_auc")` with `restore_best_weights=True`. | 50, `EarlyStopping(monitor="val_loss", patience=5)`. |
| **Checkpoint monitor** | `val_auc` (max). | `val_loss` (min). |
| **Metrics tracked** | `BinaryAccuracy`, `MAE`, `AUC`, `AUC(PR)`, `Precision`, `Recall`, `F1ScoreBinary`. | `MAE` only. |
| **Ablation study** | Automated 2 × 2 over `(use_acn × use_focal)`; prints a sorted summary table; copies the best-AUC checkpoint to `MODEL_PATH`. | None — single training run. |
| **Calibration** | MAE-minimising **threshold sweep** (`t ∈ [0.10, 0.90]`, step 0.05) + **reliability diagram with ECE**. | None. |
| **EDA cells** | Split sizes, per-split class balance, severity histogram, severity × target_class cross-tab, mislabel sample grid, post-cleaning re-plot. | Class balance bar, severity bar, mislabel sample grid, post-cleaning bars. |
| **Saved artefact** | `dyslexia_model.keras` — loadable by `inference.py` with `custom_objects=CUSTOM_OBJECTS`. | `best_model.keras` — incompatible with `inference.py` (different output semantics + no custom objects). |
| **Grad-CAM ready** | Yes — `last_conv` is preserved. | No — no named layer hook. |

### Why two different framings?

The serving stack in this repo (`inference.py`, `gradcam.py`, the front-end client) consumes a sigmoid probability and visualises it as a confidence bar plus a Grad-CAM heatmap. Keeping the v1.x line as a classifier is what makes that pipeline work end-to-end. The teammate's regression branch is useful for analysing *how strongly* a sample shows dyslexia indicators on the severity scale, but it cannot drop into the existing inference service without rewriting the post-processing.

## Running the notebooks

### Locally (v1.0 – v1.3)

```powershell
# from the repo root, with the .venv activated
jupyter notebook "colab/DyslexiaPrototype 1.3.ipynb"
```

The dataset CSV (`Dataset_Dyslexia_NoAugmentation.csv`) and images (`Dataset_Gambo_NoAugmentation.zip`) are picked up from the repo root.

### Kaggle (v1.4)

1. Open a new Kaggle notebook and attach the `adhyatmaaaa/gambo-emnist` dataset (adjust `KAGGLE_INPUT` in cell 1 if your slug differs).
2. Upload `colab/DyslexiaPrototype 1.4.ipynb`.
3. Run all cells top-to-bottom. EDA and cleaning cells (4 – 8) are non-destructive; the cleaned frame only materialises at cell 8.
4. The full 4-config ablation at `EPOCHS=12` takes ~4× a single run on T4. Drop `EPOCHS` in cell 1 for a faster first pass.

The notebook is fully self-contained on Kaggle — `dyslexia_components.py` is not required because the custom Keras objects are defined inline.

### Inference / serving

```powershell
python inference.py path/to/handwriting.png
# or, for the API
uvicorn api:app --reload
```

`inference.py` loads `dyslexia_model.keras` (or any v1.x checkpoint) with the custom objects registered in `dyslexia_components.py` and prints the predicted probability plus the Grad-CAM heatmap path.
