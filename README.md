# BOT2Vision — Automated Hand-Drawn Shapes Scoring

Automated scoring of hand-drawn shapes from images. Given a photo of a hand-drawn
shape, the goal is to predict both the **shape type** and a **quality score**,
replacing manual grading with a reproducible, model-based pipeline.

The project benchmarks a range of **classical machine learning** and
**deep learning** approaches on the same dataset and compares their accuracy.

## Task

Each image is a hand-drawn shape that has been assigned a numeric quality score.
The models treat this as an image classification problem where the target label
combines the shape and its score, e.g. `Circle_3`, `Square_1`.

**Shape types (8):**

| Code | Shape |
|------|-------|
| C  | Circle |
| S  | Square |
| T  | Triangle |
| D  | Diamond |
| W  | Wave |
| ST | Star |
| O  | Overlapped Circles |
| p  | Overlapped Pencils |

Combined with their scores, these form **34 target classes**.

## Dataset

Images are organized on disk as:

```
Data/Scores/<shape>/<score>/img<ID>-<ShapeCode>-<Score>.(png|jpg|jpeg)
```

- Filenames follow the pattern `img<ID>-<ShapeCode>-<Score>`.
- [`create dataset.ipynb`](create%20dataset.ipynb) walks the folder tree, parses
  each filename with a regex, maps shape codes to names, and builds a
  `dataset.csv` index (`image_id, shape_code, shape_name, score, filename, filepath`).
- Approximate split: **~3,437 training / 860 test** images (~4,297 total).

> **Note:** The raw image data (`Data/`), the generated `dataset.csv`, and model
> weights (`*.h5`) are excluded from version control via `.gitignore`.

## Approaches

### Machine Learning ([`machine_learning/`](machine_learning/))

Classical models trained on hand-crafted features. Features are extracted from
128×128 grayscale images using **HOG** (Histogram of Oriented Gradients),
**Hu moments**, and shape area, then standardized before training.

- [`SVM.ipynb`](machine_learning/SVM.ipynb) — Support Vector Machine (RBF kernel)
- [`RandomForest.ipynb`](machine_learning/RandomForest.ipynb) — Random Forest
- [`Gradient Boosting.ipynb`](machine_learning/Gradient%20Boosting.ipynb) / [`GB.ipynb`](machine_learning/GB.ipynb) — Gradient Boosting
- [`XGBoost.ipynb`](machine_learning/XGBoost.ipynb) — XGBoost

### Deep Learning ([`deep_learning/`](deep_learning/))

Image classifiers built with **TensorFlow / Keras** on 128×128 images
(30 epochs, with data augmentation).

- [`CNN.ipynb`](deep_learning/CNN.ipynb) — custom convolutional network
- [`ResNet.ipynb`](deep_learning/ResNet.ipynb) — ResNet
- [`MobileNetV2.ipynb`](deep_learning/MobileNetV2.ipynb) — MobileNetV2
- [`EfficientNet.ipynb`](deep_learning/EfficientNet.ipynb) / [`EfficientNetV2.ipynb`](deep_learning/EfficientNetV2.ipynb)
- [`Vision Transformer (ViT).ipynb`](deep_learning/Vision%20Transformer%20(ViT).ipynb) — ViT

Each notebook saves its outputs (classification report, training history,
accuracy/loss curves, confusion matrix) to the corresponding
`model_outputs/<model>/` folder.

## Results

Test accuracy on the held-out set (~860 images, 34 classes):

| Model | Type | Test Accuracy |
|-------|------|:-------------:|
| **Vision Transformer (ViT)** | Deep Learning | **0.98** |
| CNN | Deep Learning | 0.76 |
| ResNet | Deep Learning | 0.75 |
| XGBoost | Machine Learning | 0.74 |
| Random Forest | Machine Learning | 0.73 |
| SVM | Machine Learning | 0.68 |
| MobileNetV2 | Deep Learning | 0.67 |
| Gradient Boosting | Machine Learning | 0.65 |
| EfficientNet | Deep Learning | 0.59 |
| EfficientNetV2 | Deep Learning | 0.12 |

The **Vision Transformer** is the clear top performer (~98% accuracy). Among
classical models, XGBoost and Random Forest are strongest. The EfficientNet
variants underperformed, likely due to transfer-learning settings not suiting
this small, grayscale, hand-drawn domain.

> Metrics are read from each model's `classification_report.csv` in its
> `model_outputs/` folder; see those folders for per-class precision/recall/F1
> and confusion matrices.

## Repository Structure

```
.
├── create dataset.ipynb        # Build dataset.csv index from image filenames
├── machine_learning/
│   ├── SVM.ipynb, RandomForest.ipynb, XGBoost.ipynb, Gradient Boosting.ipynb, GB.ipynb
│   ├── accuracy.ipynb          # Accuracy comparison
│   └── model_outputs/          # Reports, plots, saved models per algorithm
├── deep_learning/
│   ├── CNN.ipynb, ResNet.ipynb, MobileNetV2.ipynb,
│   │   EfficientNet.ipynb, EfficientNetV2.ipynb, Vision Transformer (ViT).ipynb
│   └── model_outputs/          # Reports, training histories, plots per model
└── README.md
```

## Getting Started

1. Place the image data under `Data/Scores/<shape>/<score>/` following the
   `img<ID>-<ShapeCode>-<Score>` filename convention.
2. Run [`create dataset.ipynb`](create%20dataset.ipynb) to generate `dataset.csv`.
3. Open any model notebook under `machine_learning/` or `deep_learning/` and run
   it end to end. Outputs are written to the matching `model_outputs/` folder.

### Requirements

Python 3 with Jupyter and, broadly:

- **ML:** `scikit-learn`, `xgboost`, `opencv-python`, `scikit-image`, `numpy`,
  `pandas`, `joblib`, `tqdm`
- **DL:** `tensorflow` / `keras`
- **Plotting:** `matplotlib`, `seaborn`
