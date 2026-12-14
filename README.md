# DuriFormer-SC

**DuriFormer-SC: A Hybrid CNN–Transformer with Sobel Texture Fusion and Coordinate Attention for Multi-Organ Durian Disease Classification in Tropical Orchard Images**

Code for training and evaluating DuriFormer-SC on the multi-organ durian disease dataset (10 classes, 5,452 field images) collected in Vinh Long province, Vietnam.

> The paper is under review. Citation details will be added after publication.

---

## 1. Model overview

| Component | Setting |
|---|---|
| Input | 300 × 300 × 3, RGB fused with a Sobel texture map |
| Preprocessing | Gaussian blur 5 × 5 → CLAHE on L channel (clip 3.0, 8 × 8 tiles) → Sobel magnitude → `I = 0.7·E + 0.3·S` |
| Backbone | EfficientNetV2-S (ImageNet weights, Keras) |
| Attention | Coordinate attention (reduction r = 16) |
| Transformer | 6 layers, 12 heads, dim 300, FFN 1200 (GELU), dropout 0.2, [CLS] token + learnable position embedding |
| Head | Dense 512 (GELU) → Dropout 0.4 → Dense 10 (softmax) |
| Parameters | 27,719,662 (≈ 111 MB in float32) |

**Training (two phases)**

| | Phase 1 (head warm-up) | Phase 2 (fine-tuning) |
|---|---|---|
| Trainable | CA + Transformer + head (backbone frozen) | + block6k–block6o and top_conv |
| Max epochs | 45 | 30 |
| Initial LR | 5 × 10⁻⁶ (warm-up 2 epochs) | 2 × 10⁻⁶ (warm-up 3 epochs) |
| Early stopping | val_loss, patience 6 | val_accuracy, patience 12 |

Common settings: AdamW (weight decay 0.005, clipnorm 1.0), categorical focal loss (γ = 2.0, α = 0.25), balanced class weights, batch size 24.
TTA: 5 stochastic passes (rotation ±30°, shift 30%, shear 0.3, zoom 0.3, horizontal flip), seed 42.

## 2. Results (held-out test set, 648 images)

| Inference | Accuracy | Macro F1 |
|---|---|---|
| Single pass | 96.76% (627/648) | 0.9680 |
| TTA (5 runs) | 99.07% (642/648) | 0.9909 |

Results correspond to a single training run (no fixed training seed), so a new run may differ slightly.

## 3. Repository contents

| File | Description |
|---|---|
| `DuriFormer-SC.py` | Preprocessing, model, two-phase training, and evaluation (single pass and TTA) |
| `DuriFormer-SC-SinglePass.py` | Evaluation of a trained model with single-pass inference (no TTA); does not retrain |
| `Result_Build_SinglePass.png` | Console output of `DuriFormer-SC-SinglePass.py` for the model reported in the paper: accuracy per subset and classification report on the test set |
| `Build Start.png`, `Build Result.png` | Screenshots of the training run reported in the paper |
| `requirements.txt` | Python dependencies |

## 4. Dataset

Download the dataset from Mendeley Data:
Nguyen, T. (2025). *Image dataset of ten durian diseases captured in real-field conditions.* Mendeley Data, V1. https://doi.org/10.17632/mhjwyb5p48.1 (CC BY 4.0)

Place it next to the scripts with this structure (one sub-folder per class):

```
dataset_mendeley/
├── Train/        # 4,154 images
│   ├── anthracnose_disease/
│   ├── canker_disease/
│   ├── fruit_rot/
│   ├── mealybug_infestation/
│   ├── pink_disease/
│   ├── sooty_mold/
│   ├── stem_blight/
│   ├── stem_cracking_gummosis/
│   ├── thrips_disease/
│   └── yellow_leaf/
├── Validation/   # 650 images
└── Test/         # 648 images
```

The scripts check the image counts and warn if they differ from 4,154 / 650 / 648.

## 5. Installation

Tested with Python 3.11, TensorFlow 2.21.0, and OpenCV 4.13.0 on macOS (Apple M4, Metal backend).

```bash
git clone https://github.com/tannguyenbsp/DuriFormer-SC.git
cd DuriFormer-SC
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

On Apple Silicon, also install the Metal plugin to use the GPU:

```bash
pip install tensorflow-metal
```

On Linux with an NVIDIA GPU, install `tensorflow[and-cuda]` instead of `tensorflow`.

## 6. Usage

**Train and evaluate**

```bash
python3 DuriFormer-SC.py
```

On macOS, `caffeinate -i python3 DuriFormer-SC.py` prevents the computer from sleeping during training.

Outputs:
- `DuriFormerSC_final.keras`: final model (best validation accuracy of the two phases)
- training curves, confusion matrices, ROC and precision–recall curves in `results_plots/`
- accuracy, classification report, and TTA results printed to the console

Training took about 4.1 h on an Apple M4 (24 GB unified memory); the full run including TTA evaluation took about 295 min.

> **Warning:** running the script again retrains the model and overwrites `DuriFormerSC_final.keras`. Back up the file first if you want to keep it.

**Evaluate a trained model with single-pass inference (no TTA)**

This script loads `DuriFormerSC_final.keras` and predicts each image once, without retraining:

```bash
python3 DuriFormer-SC-SinglePass.py
```

Requirements: `DuriFormerSC_final.keras` and `dataset_mendeley/` in the same folder as the script.

Outputs:
- accuracy and number of misclassified images for Train, Validation, and Test (printed to the console)
- `results_plots/classification_report_noTTA.txt`
- `results_plots/confusion_matrix_noTTA.png` and `results_plots/confusion_matrix_normalized_noTTA.png`
- `results_plots/roc_curve_noTTA.png` and `results_plots/precision_recall_curve_noTTA.png`
- `results_plots/test_wrong_noTTA.csv`: list of misclassified test images
- `predictions/{Train,Val,Test}_noTTA.npz`: cached class probabilities

Options at the top of the script:
- `SETS = ["Test"]` evaluates the test set only (faster).
- `FORCE_PREDICT = True` ignores the cached `.npz` files and predicts again. The cache is also ignored automatically if the model file is newer than the cache.

To classify a single image, uncomment the last line of the script or call:

```python
predict("path/to/image.png")
```

Expected output for the model reported in the paper (see `Result_Build_SinglePass.png`):

| Subset | Accuracy (single pass) | Misclassified |
|---|---|---|
| Train | 96.41% | 149 / 4,154 |
| Validation | 96.62% | 22 / 650 |
| Test | 96.76% | 21 / 648 |

Test set: macro precision 0.9692, macro recall 0.9681, macro F1 0.9680.

## 7. Citation

If you use this code, please cite the dataset:

```bibtex
@article{nguyen2025durian,
  author  = {Nguyen, Tan},
  title   = {Image dataset of ten durian diseases captured in real-field conditions from a family orchard in Vinh Long, Vietnam},
  journal = {Data in Brief},
  volume  = {63},
  pages   = {112244},
  year    = {2025},
  doi     = {10.1016/j.dib.2025.112244}
}
```

## 8. Contact

Tan Nguyen, GitHub: [@tannguyenbsp](https://github.com/tannguyenbsp)
