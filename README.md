# African Plum Quality Classification

A deep learning computer vision project classifying **4,507 African plum images** across 6 quality and defect categories: `bruised`, `cracked`, `rotten`, `spotted`, `unaffected`, and `unripe`.

## Setup & Usage

### Environment Requirements
* **Platform:** Kaggle Notebooks (or local machine with CUDA-enabled GPU)
* **Hardware:** Tesla T4 GPU (16 GB VRAM recommended; CPU works for single-image inference)
* **Python:** 3.10+

## Package Installation

If running outside Kaggle (which pre-installs most of these), install the dependencies with:

pip install torch torchvision scikit-learn matplotlib seaborn pillow opencv-python

## Dataset Structure Assumed

The notebook expects the African Plums Dataset (4,507 RGB images across 6 class folders):

```text
african_plums/
├── bruised/       (319 images)
├── cracked/       (162 images)
├── rotten/        (720 images)
├── spotted/       (759 images)
├── unaffected/    (1,721 images)
└── unripe/        (826 images)
```

## How to Train & Evaluate

Attach the African Plums Dataset to the Kaggle notebook (or update the dataset root path variable at the top of the notebook).
Run all cells sequentially (Run All).
Training: Automatically creates a stratified 70% Train (3,154) / 15% Val (676) / 15% Test (677) split (SEED=42), applies domain-safe augmentations and square-root class weights, and trains EfficientNet-B2 at 300×300 for 12 epochs, saving the best checkpoint based on Validation Macro F1.
Evaluation: Loads the best checkpoint and evaluates on the held-out test set to generate the classification report, confusion matrix, and Grad-CAM visualizations.

## How to Run Inference

Run the final inference/benchmark cell in the notebook on a single RGB image (or test loader) to output the predicted defect class, confidence score, and inference latency (~12.17 ms/image on Tesla T4).

## Approach & Experimental Results

Because the dataset is imbalanced, with far more `unaffected` plums than minority defect classes like `cracked` and `bruised`, I ran a series of controlled experiments on Kaggle (Tesla T4 GPU) to compare architectures and data splits:

| Model | Data Split | Epochs | Test Accuracy | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **EfficientNet-B0** (Baseline) | 70 / 15 / 15 | 18 | **71.05%** | Baseline comparison run |
| **EfficientNet-B2** (Primary) | 70 / 15 / 15 | 12 | **72.23%** | Best overall accuracy (300×300 input, stronger `bruised` recall) |
| **EfficientNet-B2** (Experiment) | 80 / 10 / 10 | 12 | **72.06%** | Improved `cracked` recall (75.00%, 0.6154 F1) on a smaller 451-image test set |

### Visualizations

**Training Curves (EfficientNet-B2, 12 Epochs):**

<img src="African%20plum%20classification/Result/efficientnetb2.png" alt="Training Curves" width="100%" />

**Confusion Matrix — EfficientNet-B0 (Test Set, 71.05%):**

<img src="African%20plum%20classification/Result/testset_confusion_matrix.png" alt="EfficientNet-B0 Confusion Matrix" width="600" />

**Confusion Matrix — EfficientNet-B2 (72.23%):**

<img src="African%20plum%20classification/Result/efficientnet_confusion_matrix.png" alt="EfficientNet-B2 Confusion Matrix" width="600" />

**Correct Predictions (Sample Outputs):**

<img src="African%20plum%20classification/Result/correct_predictions.png" alt="Correct Predictions" width="100%" />

**Grad-CAM Error Analysis (Misclassifications):**

<img src="African%20plum%20classification/Result/grad%20cam%20for%20misclassification.png" alt="Grad-CAM Misclassifications" width="100%" />


## Key Findings
* **Consistent performers:** `unaffected`, `rotten`, and `unripe` reliably reached ~0.80 F1-scores across runs.
* **Primary challenge:** `bruised` remains the hardest class to distinguish from `unaffected` and `spotted` due to subtle surface discoloration.
* **Split comparison:** Moving from 70/15/15 to 80/10/10 increased training volume and raised `cracked` recall to **75.00%**, but overall accuracy remained nearly flat (**72.06%** vs. **72.23%**) while shrinking the test set to 451 images. With only 16 `cracked` test samples in the 10% split, the 70/15/15 EfficientNet-B2 model is retained as the primary benchmark for statistical reliability.

## Model Weights & Reproducibility

Trained `.pth` checkpoint files are excluded from this repository to keep it lightweight. To reproduce the final **EfficientNet-B2 (70/15/15 split, 72.23% accuracy)** model:

1. Download the **African Plums Dataset** from Kaggle (`Arnaud Fadja`, 4,507 images across 6 classes) and attach it to a Kaggle notebook with a **Tesla T4 GPU** accelerator enabled.
2. Open and run the notebook inside `African plum classification/` from top to bottom.
3. The script uses a fixed random seed (`SEED=42`) for the stratified 70% Train / 15% Val / 15% Test split and saves the best checkpoint based on Validation Macro F1.


## Repository Structure

```text
African plum classification/
├── Notebook/
│   └── fork-of-african-plum-sort (2).ipynb
└── Result/
    ├── classification_report.txt
    ├── correct_prediction.png
    ├── efficientnetb2.png
    ├── efficientnet_confusion_matrix.png
    ├── grad cam for misclassification.png
    └── testset_confusion_matrix.png
README.md

