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
.                                        # Repo root
├── create dataset.ipynb                 # Build dataset.csv index from image filenames
│
├── machine_learning/                    # Classical ML on hand-crafted features (HOG + Hu moments + area)
│   ├── SVM.ipynb                        # Support Vector Machine (RBF kernel)
│   ├── SVM_demo.ipynb                   # Lightweight SVM demo / scratch notebook
│   ├── RandomForest.ipynb               # Random Forest classifier
│   ├── XGBoost.ipynb                    # XGBoost classifier
│   ├── Gradient Boosting.ipynb          # Gradient Boosting (full run)
│   ├── GB.ipynb                         # Gradient Boosting (variant)
│   ├── accuracy.ipynb                   # Cross-model accuracy comparison
│   └── model_outputs/                   # One subfolder per algorithm (artifacts below)
│       ├── SVM/                         #   classification_report.csv, confusion_matrix.png
│       ├── randomForest/                #   + precision_recall_per_class.png, class_distribution.png
│       ├── XGBoost/                     #   + feature_importance.png
│       └── Gradient Boosting(GB)/       #   (RF folder also saves random_forest_model.pkl)
│
├── deep_learning/                       # TensorFlow / Keras image classifiers (128×128, 30 epochs)
│   ├── CNN.ipynb                        # Custom convolutional network
│   ├── ResNet.ipynb                     # ResNet
│   ├── ResNet-Copy1.ipynb               # ResNet experiment variant
│   ├── MobileNetV2.ipynb                # MobileNetV2
│   ├── EfficientNet.ipynb               # EfficientNet
│   ├── EfficientNetV2.ipynb             # EfficientNetV2
│   ├── Vision Transformer (ViT).ipynb   # Vision Transformer (best model, ~0.98 accuracy)
│   ├── other.ipynb                      # Misc / scratch experiments
│   └── model_outputs/                   # One subfolder per model (artifacts below)
│       ├── CNN/                         #   classification_report.csv
│       ├── resNet/                      #   + training_history_*.{csv,json}
│       ├── mobileNetV2/                 #   + accuracy_plot.png, loss_plot.png
│       ├── efficientnet/                #   + confusion_matrix / precision_recall plots
│       ├── efficientnetV2/              #   (same artifact set as above)
│       └── visionTransformer/           #   (same artifact set as above)
│
├── .gitignore                           # Excludes Data/, dataset.csv, *.h5
└── README.md                            # This file — project overview and documentation
```

**Conventions**

- `machine_learning/` — classical models on hand-crafted features (HOG + Hu
  moments + area); outputs include a saved model (`.pkl`) where applicable.
- `deep_learning/` — end-to-end CNN/transformer classifiers; outputs include
  training-history logs (`.csv`/`.json`) and accuracy/loss curves.
- Every notebook writes its artifacts to a matching `model_outputs/<model>/`
  folder, so results are reproducible and directly comparable across models.
- Generated/large files (`Data/`, `dataset.csv`, `*.h5` weights) are
  intentionally **not** tracked in git.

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
