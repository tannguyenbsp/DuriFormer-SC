# Evaluate DuriFormerSC_final.keras WITHOUT TTA: each image is predicted ONCE (single-pass inference)
# Same outputs as the 'Evaluation' part of the training script: accuracy table, classification report,
# confusion matrices, ROC, precision-recall curves, and predict() for one image - but WITHOUT test-time augmentation.
# - model.predict runs exactly once per subset; the probabilities are saved to a .npz file
# - On later runs, the .npz file is reloaded and the model is NOT run again (set FORCE_PREDICT=True to re-run)
# Run in the same folder as the training script (requires dataset_mendeley/ and DuriFormerSC_final.keras)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as preprocess_input_v2
from sklearn.metrics import (classification_report, confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score)
from sklearn.preprocessing import label_binarize
from itertools import cycle
from PIL import Image

# ────────────────────────────────────────────────
# Parameters: must MATCH the training script (checked against the current DuriFormer-SC training code)
#   - Model saved at the end of training: Model.save('DuriFormerSC_final.keras')
#   - BATCHSIZE = 24, IMG_SIZE = (300, 300), NUM_CLASSES = 10
#   - Data: published split Train 4,154 / Validation 650 / Test 648
#   - Architecture (for reference only; load_model rebuilds it from the .keras file):
#     EfficientNetV2-S (imagenet) + CoordinateAttention(reduction=16)
#     + Transformer: 6 layers, 12 heads, PROJECTION_DIM = 300, dropout 0.2 / head Dense 512 + Dropout 0.4
# ────────────────────────────────────────────────
MODEL_PATH = 'DuriFormerSC_final.keras'
BATCHSIZE = 24
IMG_SIZE = (300, 300)
NUM_CLASSES = 10
DATA_DIRS = {"Train": 'dataset_mendeley/Train/',
             "Val":   'dataset_mendeley/Validation/',
             "Test":  'dataset_mendeley/Test/'}
EXPECTED_COUNTS = {"Train": 4154, "Val": 650, "Test": 648}   # warning only, does not stop the script
SETS = ["Train", "Val", "Test"]     # to evaluate the test set only: SETS = ["Test"]
PRED_DIR = 'predictions'
FORCE_PREDICT = False               # True = ignore the cache and predict again
# The cache is ignored automatically if the model file is NEWER than the .npz file (i.e. the model was retrained).

# Preprocessing: SAME as custom_preprocess in the training script
# GaussianBlur (5,5) -> CLAHE (clipLimit=3.0, 8x8 tiles) on the L channel -> blend 0.7*image + 0.3*Sobel
CLAHE_CLIP = 3.0
CLAHE_TILE = (8, 8)
BLUR_KSIZE = (5, 5)
IMG_WEIGHT = 0.7
SOBEL_WEIGHT = 0.3

os.makedirs('results_plots', exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

# ────────────────────────────────────────────────
# Custom layers: copied unchanged from the training script so that the model can be loaded
# ────────────────────────────────────────────────
class CoordinateAttention(layers.Layer):
    def __init__(self, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction

    def build(self, input_shape):
        self.channels = input_shape[-1]
        self.conv1 = layers.Conv2D(self.channels // self.reduction, 1, activation='relu')
        self.bn   = layers.BatchNormalization()
        self.conv_h = layers.Conv2D(self.channels, 1, activation='sigmoid')
        self.conv_w = layers.Conv2D(self.channels, 1, activation='sigmoid')
        super().build(input_shape)

    def call(self, inputs):
        b, h, w, c = tf.shape(inputs)[0], inputs.shape[1], inputs.shape[2], inputs.shape[3]
        x_h = tf.reduce_mean(inputs, axis=1, keepdims=True)
        x_w = tf.reduce_mean(inputs, axis=2, keepdims=True)
        x_w = tf.transpose(x_w, [0, 2, 1, 3])
        y = tf.concat([x_h, x_w], axis=1)
        y = self.conv1(y)
        y = self.bn(y)
        y = tf.nn.relu(y)
        x_h, x_w = tf.split(y, 2, axis=1)
        x_w = tf.transpose(x_w, [0, 2, 1, 3])
        a_h = self.conv_h(x_h)
        a_w = self.conv_w(x_w)
        return inputs * tf.broadcast_to(a_h, [b, h, w, c]) * tf.broadcast_to(a_w, [b, h, w, c])

    def get_config(self):
        config = super().get_config()
        config.update({"reduction": self.reduction})
        return config


class ClsTokenAndPosEmbedding(layers.Layer):
    def __init__(self, num_patches, dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.dim = dim

    def build(self, input_shape):
        init = tf.keras.initializers.RandomNormal(stddev=0.02)
        self.cls_token = self.add_weight(name="cls_token", shape=(1, 1, self.dim),
                                         initializer=init, trainable=True)
        self.pos_embedding = self.add_weight(name="pos_embedding",
                                             shape=(1, self.num_patches + 1, self.dim),
                                             initializer=init, trainable=True)
        super().build(input_shape)

    def call(self, x):
        b = tf.shape(x)[0]
        cls = tf.broadcast_to(self.cls_token, [b, 1, self.dim])
        x = tf.concat([cls, x], axis=1)
        return x + self.pos_embedding

    def get_config(self):
        config = super().get_config()
        config.update({"num_patches": self.num_patches, "dim": self.dim})
        return config


def custom_preprocess(image):
    image = np.clip(image, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(image, BLUR_KSIZE, 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mag = np.uint8(255 * sobel_mag / (np.max(sobel_mag) + 1e-6))
    texture_enhanced = cv2.addWeighted(enhanced, IMG_WEIGHT, np.stack([sobel_mag]*3, axis=-1),
                                       SOBEL_WEIGHT, 0)
    return preprocess_input_v2(texture_enhanced.astype(np.float32))


IMG_EXT = ('.png', '.jpg', '.jpeg')

def folder_df(root):
    rows = []
    for cls in sorted(os.listdir(root)):
        cls_dir = os.path.join(root, cls)
        if os.path.isdir(cls_dir):
            rows += [(os.path.join(cls_dir, f), cls) for f in sorted(os.listdir(cls_dir))
                     if not f.startswith('.') and f.lower().endswith(IMG_EXT)]
    return pd.DataFrame(rows, columns=['filepath', 'label'])

# ────────────────────────────────────────────────
# Predict ONCE per subset (with cache)
# ────────────────────────────────────────────────
eval_gen = ImageDataGenerator(preprocessing_function=custom_preprocess)
_model = None

def get_model():
    """Load the model only when a prediction is needed (not loaded if the cache exists)."""
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(
            MODEL_PATH,
            custom_objects={"CoordinateAttention": CoordinateAttention,
                            "ClsTokenAndPosEmbedding": ClsTokenAndPosEmbedding},
            compile=False)
        print("Loaded:", MODEL_PATH)
    return _model

def predict_once(name):
    """Return (probs, y_true, filepaths, labels). Predicts exactly once and saves to .npz."""
    cache = os.path.join(PRED_DIR, f'{name}_noTTA.npz')
    stale = (os.path.exists(cache) and os.path.exists(MODEL_PATH)
             and os.path.getmtime(MODEL_PATH) > os.path.getmtime(cache))
    if stale:
        print(f"[{name}] {MODEL_PATH} is newer than the cache -> predicting again")
    if os.path.exists(cache) and not FORCE_PREDICT and not stale:
        d = np.load(cache, allow_pickle=False)
        print(f"[{name}] loaded predictions from {cache} (no prediction run)")
        return d['probs'], d['y_true'], d['filepaths'], list(d['labels'])

    df = folder_df(DATA_DIRS[name])
    if len(df) != EXPECTED_COUNTS.get(name, len(df)):
        print(f"[{name}] WARNING: found {len(df)} images, the published split has {EXPECTED_COUNTS[name]}")
    gen = eval_gen.flow_from_dataframe(
        df, x_col='filepath', y_col='label', target_size=IMG_SIZE,
        class_mode='categorical', shuffle=False, batch_size=BATCHSIZE)
    probs = get_model().predict(gen, steps=len(gen), verbose=1)
    y_true = np.asarray(gen.classes)
    filepaths = np.asarray(gen.filepaths)
    labels = list(gen.class_indices.keys())
    np.savez(cache, probs=probs, y_true=y_true, filepaths=filepaths, labels=np.asarray(labels))
    print(f"[{name}] saved predictions: {cache}")
    return probs, y_true, filepaths, labels

results = {name: predict_once(name) for name in SETS}

# The class order must be the same across subsets (the training script takes class_dict from Train)
_lbl = [r[3] for r in results.values()]
assert all(l == _lbl[0] for l in _lbl), "Class folder names differ between Train/Validation/Test"
labels = _lbl[0]
class_dict = {c: i for i, c in enumerate(labels)}
assert len(labels) == NUM_CLASSES, f"Found {len(labels)} classes, NUM_CLASSES = {NUM_CLASSES}"
print("Class dictionary:", class_dict)

# Everything below uses the saved results only; model.predict is NOT called again
print(f"\n{'Set':<6} {'Acc (no TTA)':>13} {'Wrong':>10}")
for name, (probs, y_true, _, _) in results.items():
    y_pred = np.argmax(probs, axis=1)
    n_wrong = int(np.sum(y_pred != y_true))
    print(f"{name:<6} {np.mean(y_pred == y_true):>13.4f} {n_wrong:>5}/{len(y_true)}")

# ────────────────────────────────────────────────
# Classification report + confusion matrix cho TEST (no TTA)
# ────────────────────────────────────────────────
if "Test" in results:
    probs, y_true, test_files, _ = results["Test"]
    y_pred = np.argmax(probs, axis=1)
    test_acc = np.mean(y_pred == y_true)

    print(f"\nTest Accuracy (no TTA, single pass): {test_acc:.4f}")
    report = classification_report(y_true, y_pred, target_names=labels, digits=4)
    print("\nClassification Report - Test (no TTA):")
    print(report)
    with open('results_plots/classification_report_noTTA.txt', 'w') as f:
        f.write(f"Test Accuracy (no TTA): {test_acc:.4f}\n\n{report}")

    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - Test, no TTA (Acc: {test_acc:.4f})')
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('results_plots/confusion_matrix_noTTA.png', dpi=400, bbox_inches='tight')
    plt.show()

    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Normalized Confusion Matrix - Test, no TTA\nAcc: {test_acc:.4f}')
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('results_plots/confusion_matrix_normalized_noTTA.png', dpi=400, bbox_inches='tight')
    plt.show()

    # ROC Curve (no TTA)
    y_true_bin = label_binarize(y_true, classes=range(NUM_CLASSES))
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(NUM_CLASSES):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(NUM_CLASSES)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(NUM_CLASSES):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= NUM_CLASSES
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(all_fpr, mean_tpr)

    color_list = ['aqua', 'darkorange', 'cornflowerblue', 'green', 'red',
                  'purple', 'brown', 'pink', 'gray', 'olive']
    plt.figure(figsize=(10, 8))
    for i, color in zip(range(NUM_CLASSES), cycle(color_list)):
        plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f'{labels[i]} (AUC = {roc_auc[i]:.3f})')
    plt.plot(fpr["macro"], tpr["macro"], color='navy', linestyle='--', lw=3,
             label=f'Macro Avg (AUC = {roc_auc["macro"]:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('Multi-class ROC Curve (no TTA)')
    plt.legend(loc="lower right"); plt.grid(True); plt.tight_layout()
    plt.savefig('results_plots/roc_curve_noTTA.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Precision-Recall Curve (no TTA)
    plt.figure(figsize=(10, 8))
    for i, color in zip(range(NUM_CLASSES), cycle(color_list)):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], probs[:, i])
        ap = average_precision_score(y_true_bin[:, i], probs[:, i])
        plt.plot(recall, precision, color=color, lw=2, label=f'{labels[i]} (AP = {ap:.3f})')
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title('Multi-class Precision-Recall Curve (no TTA)')
    plt.legend(loc="lower left"); plt.grid(True); plt.tight_layout()
    plt.savefig('results_plots/precision_recall_curve_noTTA.png', dpi=300, bbox_inches='tight')
    plt.show()

    # List misclassified test images (for visual inspection) and save them to CSV
    wrong = np.where(y_pred != y_true)[0]
    print(f"\n{len(wrong)} misclassified test images:")
    for i in wrong:
        print(f"  {test_files[i]}  | true: {labels[y_true[i]]}  -> predicted: {labels[y_pred[i]]} "
              f"({probs[i, y_pred[i]]:.3f})")
    pd.DataFrame({
        'filepath': test_files[wrong],
        'true': [labels[k] for k in y_true[wrong]],
        'pred': [labels[k] for k in y_pred[wrong]],
        'prob_pred': probs[wrong, y_pred[wrong]],
    }).to_csv('results_plots/test_wrong_noTTA.csv', index=False)


# ────────────────────────────────────────────────
# Predict one image (single pass, no TTA) - same as predict() in the training script
# Resized with PIL (bilinear) as in the training script; the generator above uses 'nearest',
# so the probabilities may differ very slightly from the results in the tables.
# ────────────────────────────────────────────────
def predict(img_path, img_size=IMG_SIZE, show=True):
    img = Image.open(img_path).convert('RGB').resize(img_size)
    x = custom_preprocess(np.array(img, dtype=np.float32))[np.newaxis]
    probs = get_model().predict(x, verbose=0)[0]
    top = int(np.argmax(probs))
    if show:
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 1, 1); plt.imshow(img); plt.title("Input Image"); plt.axis('off')
        plt.subplot(2, 1, 2)
        bars = plt.barh(labels, probs)
        plt.xlabel('Probability'); plt.title('Class Probabilities')
        plt.bar_label(bars, fmt='%.4f'); plt.xlim(0, 1.05)
        plt.tight_layout(); plt.show()
    print(f"Predicted class: {labels[top]} (Probability: {probs[top]:.4f})")
    return labels[top], probs[top]

# Example: first image of the test set
# predict(results["Test"][2][0])
