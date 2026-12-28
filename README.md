# African Plum Quality Classification

A deep learning computer vision project classifying **4,507 African plum images** across 6 quality and defect categories: `bruised`, `cracked`, `rotten`, `spotted`, `unaffected`, and `unripe`.

## Approach & Experimental Results

Because the dataset is imbalanced—with far more `unaffected` plums than minority defect classes like `cracked` and `bruised`—I ran a series of controlled experiments on Kaggle (Tesla T4 GPU) to compare architectures and data splits:

| Model | Data Split | Epochs | Test Accuracy | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **EfficientNet-B0** (Baseline) | 70 / 15 / 15 | 18 | **71.05%** | Baseline comparison run |
| **EfficientNet-B2** (Primary) | 70 / 15 / 15 | 12 | **72.23%** | Best overall accuracy (300×300 input, stronger `bruised` recall) |
| **EfficientNet-B2** (Experiment) | 80 / 10 / 10 | 12 | **72.06%** | Improved `cracked` recall (75.00%, 0.6154 F1) on a smaller 451-image test set |

### Visualizations

**Training Curves (EfficientNet-B2, 12 Epochs):**

<img src="African%20plum%20classification/Result/efficientnetb2.png" alt="Training Curves" width="100%" />

**Confusion Matrices — EfficientNet-B0 vs. EfficientNet-B2:**

| EfficientNet-B0 (Test Set, 71.05%) | EfficientNet-B2 (72.23%) |
| :---: | :---: |
| <img src="African%20plum%20classification/Result/testset_confusion_matrix.png" alt="EfficientNet-B0 Confusion Matrix" height="380" /> | <img src="African%20plum%20classification/Result/efficientnet_confusion_matrix.png" alt="EfficientNet-B2 Confusion Matrix" height="380" /> |

**Grad-CAM Error Analysis (Misclassifications):**

<img src="African%20plum%20classification/Result/grad%20cam%20for%20misclassification.png" alt="Grad-CAM Misclassifications" width="100%" />


## Key Findings
* **Consistent performers:** `unaffected`, `rotten`, and `unripe` reliably reached ~0.80 F1-scores across runs.
* **Primary challenge:** `bruised` remains the hardest class to distinguish from `unaffected` and `spotted` due to subtle surface discoloration.
* **Split comparison:** Moving from 70/15/15 to 80/10/10 increased training volume and raised `cracked` recall to **75.00%**, but overall accuracy remained nearly flat (**72.06%** vs. **72.23%**) while shrinking the test set to 451 images. With only 16 `cracked` test samples in the 10% split, the 70/15/15 EfficientNet-B2 model is retained as the primary benchmark for statistical reliability.

## Repository Structure

```text
African plum classification/
├── Notebook/
│   └── fork-of-african-plum-sort (2).ipynb
├── Result/
│   ├── efficientnetb2.png
│   ├── efficientnet_confusion_matrix.png
│   ├── grad cam for misclassification.png
│   └── testset_confusion_matrix.png
└── README.md
