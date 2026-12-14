#find . -name ".DS_Store" -delete
#rm -rf ~/.keras/*
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
from itertools import cycle
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.applications import EfficientNetV2S
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input as preprocess_input_v2
from PIL import Image
from tqdm import tqdm
import warnings
import cv2
import tensorflow_hub as hub
from datetime import datetime
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings('ignore')

print("TensorFlow version:", tf.__version__)

start_time = datetime.now()
print("Start time:", start_time.strftime("%Y-%m-%d %H:%M:%S"))

# ────────────────────────────────────────────────
# Parameters
# ────────────────────────────────────────────────
BATCHSIZE = 24
IMG_SIZE = (300, 300)           
NUM_CLASSES = 10
NUM_HEADS = 12
TRANSFORMER_LAYERS = 6
PROJECTION_DIM = 300

# [DATA] Train 4,154 / Validation 650 / Test 648
train_dir = 'dataset_mendeley/Train/'
val_dir   = 'dataset_mendeley/Validation/'
test_dir  = 'dataset_mendeley/Test/'

os.makedirs('results_plots', exist_ok=True)

# ────────────────────────────────────────────────
# repair data
# ────────────────────────────────────────────────
IMG_EXT = ('.png', '.jpg', '.jpeg')

def folder_df(root):
    """Read images by class folder: subfolder name = label. Skips hidden files (.DS_Store) and non-image files."""
    rows = []
    for cls in sorted(os.listdir(root)):
        cls_dir = os.path.join(root, cls)
        if os.path.isdir(cls_dir):
            rows += [(os.path.join(cls_dir, f), cls) for f in sorted(os.listdir(cls_dir))
                     if not f.startswith('.') and f.lower().endswith(IMG_EXT)]
    return pd.DataFrame(rows, columns=['filepath', 'label'])

df_train = folder_df(train_dir)
df_val   = folder_df(val_dir)
df_test  = folder_df(test_dir)

# Number of images per split (split used in the paper: 4,154 / 650 / 648)
print(f"Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")

# ────────────────────────────────────────────────
# Custom preprocessing
# ────────────────────────────────────────────────
def custom_preprocess(image):
    image = np.clip(image, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mag = np.uint8(255 * sobel_mag / (np.max(sobel_mag) + 1e-6))
    texture_enhanced = cv2.addWeighted(enhanced, 0.7, np.stack([sobel_mag]*3, axis=-1), 0.3, 0)
    texture_enhanced = texture_enhanced.astype(np.float32)
    return preprocess_input_v2(texture_enhanced)

# Augmentation
data_gen = ImageDataGenerator(
    preprocessing_function=custom_preprocess,
    rotation_range=30,
    width_shift_range=0.30,
    height_shift_range=0.30,
    shear_range=0.30,
    zoom_range=0.30,
    horizontal_flip=True,
    brightness_range=(0.8, 1.2),
)

data_valid_gen = ImageDataGenerator(preprocessing_function=custom_preprocess)
data_test_gen  = ImageDataGenerator(preprocessing_function=custom_preprocess)

train_gen = data_gen.flow_from_dataframe(
    df_train, x_col='filepath', y_col='label',
    target_size=IMG_SIZE, class_mode='categorical', shuffle=True, batch_size=BATCHSIZE
)

valid_gen = data_valid_gen.flow_from_dataframe(
    df_val, x_col='filepath', y_col='label',
    target_size=IMG_SIZE, class_mode='categorical', shuffle=False, batch_size=BATCHSIZE
)

test_gen = data_test_gen.flow_from_dataframe(
    df_test, x_col='filepath', y_col='label',
    target_size=IMG_SIZE, class_mode='categorical', shuffle=False, batch_size=BATCHSIZE
)

class_dict = train_gen.class_indices
labels = list(class_dict.keys())
print("Class dictionary:", class_dict)
assert valid_gen.class_indices == class_dict and test_gen.class_indices == class_dict, \
    "Class folder names in Train/Validation/Test do not match"

y_train = train_gen.classes
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = dict(enumerate(class_weights))

# ────────────────────────────────────────────────
# Focal Loss & Coordinate Attention
# ────────────────────────────────────────────────
def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fixed(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow(1 - y_pred, gamma)
        loss = weight * cross_entropy
        return tf.reduce_sum(loss, axis=-1)
    return focal_loss_fixed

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
        out = inputs * tf.broadcast_to(a_h, [b, h, w, c]) * tf.broadcast_to(a_w, [b, h, w, c])
        return out

    def get_config(self):
        config = super().get_config()
        config.update({"reduction": self.reduction})
        return config

# The old version used tf.Variable inside a Lambda and an Embedding called on a constant tensor -> they might not be trained/saved.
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

# ────────────────────────────────────────────────
# Model DuriFormer-SC
# ────────────────────────────────────────────────
def create_cnn_transformer_model():
    inputs = layers.Input(shape=(*IMG_SIZE, 3))

    base_model = EfficientNetV2S(
        include_top=False,
        weights='imagenet',
        input_tensor=inputs
    )
    base_model.trainable = False

    # Compute NUM_PATCHES dynamically
    dummy_input = tf.zeros((1, *IMG_SIZE, 3))
    feat = base_model(dummy_input)
    h, w, c = feat.shape[1:]
    NUM_PATCHES = h * w
    print(f"Feature map size: {h}x{w}, Channels: {c}, NUM_PATCHES = {NUM_PATCHES}")

    x = base_model.output
    x = CoordinateAttention(reduction=16)(x)

    x = layers.Conv2D(PROJECTION_DIM, kernel_size=1, padding='same')(x)
    x = layers.Reshape((NUM_PATCHES, PROJECTION_DIM))(x)

    x = ClsTokenAndPosEmbedding(NUM_PATCHES, PROJECTION_DIM, name="cls_pos_embed")(x)

    for _ in range(TRANSFORMER_LAYERS):
        y = layers.LayerNormalization(epsilon=1e-6)(x)
        attn = layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=PROJECTION_DIM // NUM_HEADS)(y, y)
        attn = layers.Dropout(0.2)(attn) #0.1
        x = layers.Add()([x, attn])

        y = layers.LayerNormalization(epsilon=1e-6)(x)
        ffn = layers.Dense(PROJECTION_DIM * 4, activation='gelu')(y)
        ffn = layers.Dense(PROJECTION_DIM)(ffn)
        ffn = layers.Dropout(0.2)(ffn) #0.15
        x = layers.Add()([x, ffn])

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = x[:, 0, :]
    x = layers.Dense(512, activation='gelu')(x)
    x = layers.Dropout(0.4)(x) #0.55 
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    return models.Model(inputs, outputs), base_model

# so that both sets are evaluated with the SAME procedure.
def tta_predict(model, df=None, n_runs=5, seed=42):
    if df is None:
        df = df_test
    tta_gen = ImageDataGenerator(
        preprocessing_function=custom_preprocess,
        rotation_range=30,
        width_shift_range=0.30,
        height_shift_range=0.30,
        shear_range=0.30,
        zoom_range=0.30,
        horizontal_flip=True,
    ).flow_from_dataframe(
        df, x_col='filepath', y_col='label',
        target_size=IMG_SIZE, class_mode='categorical',
        shuffle=False, batch_size=BATCHSIZE, seed=seed
    )
    predictions = []
    for _ in range(n_runs):
        predictions.append(model.predict(tta_gen, steps=len(tta_gen), verbose=0))
        tta_gen.reset()
    return np.mean(predictions, axis=0)

# ────────────────────────────────────────────────
# Build & compile
# ────────────────────────────────────────────────
Model, base_model = create_cnn_transformer_model()

PHASE1_LR = 5e-6
PHASE2_LR = 2e-6  

Model.compile(
    optimizer=AdamW(learning_rate=PHASE1_LR, weight_decay=0.005, clipnorm=1.0),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
)

class WarmupLR(tf.keras.callbacks.Callback):
    """Increase LR linearly during the first few epochs, then let ReduceLROnPlateau take over."""
    def __init__(self, base_lr, warmup_epochs=3):
        super().__init__()
        self.base_lr = base_lr
        self.warmup_epochs = warmup_epochs

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
            self.model.optimizer.learning_rate.assign(lr)

class LearningRateLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        lr = tf.keras.backend.get_value(self.model.optimizer.learning_rate)
        print(f"Epoch {epoch + 1}: LR = {lr:.2e}")

class NanDebugger(tf.keras.callbacks.Callback):
    def on_batch_end(self, batch, logs=None):
        if logs.get('loss') is not None and np.isnan(logs.get('loss')):
            print(f"NaN loss at batch {batch}")
            self.model.stop_training = True

def make_callbacks(phase, base_lr, es_patience, lr_patience, min_lr, monitor='val_loss',
                   warmup_epochs=3):
    mode = 'min' if 'loss' in monitor else 'max'
    min_delta = 1e-4 if mode == 'min' else 1e-3
    return [
        WarmupLR(base_lr, warmup_epochs=warmup_epochs),
        EarlyStopping(monitor=monitor, patience=es_patience, min_delta=min_delta,
                      restore_best_weights=True, mode=mode, verbose=1),
        ReduceLROnPlateau(monitor=monitor, mode=mode, factor=0.5, patience=lr_patience,
                          min_lr=min_lr, cooldown=1, verbose=1),
        ModelCheckpoint(f'best_phase{phase}_loss.keras', monitor='val_loss',
                        save_best_only=True, mode='min', verbose=1),
        ModelCheckpoint(f'best_phase{phase}_acc.keras', monitor='val_accuracy',
                        save_best_only=True, mode='max', verbose=1),
        LearningRateLogger(),
        NanDebugger(),
    ]


# "fine-tuning improves by X%", compare against a separate run: backbone frozen, trained to convergence.
PHASE1_EPOCHS = 45
PHASE2_EPOCHS = 30   # in the previous run, phase 2 stopped at epoch 13 while val acc was still increasing

print("\n=== Phase 1: Head warm-up ===")
history_phase1 = Model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=PHASE1_EPOCHS,
    callbacks=make_callbacks(1, PHASE1_LR, es_patience=6, lr_patience=3, min_lr=1e-6,
                             warmup_epochs=2),
    class_weight=class_weights_dict
)

# Load best weights from phase 1
print("\nLoading best weights from phase 1 (val_loss)...")
Model.load_weights('best_phase1_loss.keras')
phase1_val = Model.evaluate(valid_gen, verbose=0)
print(f"Phase 1 best -> val_loss={phase1_val[0]:.4f}, val_acc={phase1_val[1]:.4f}")


# (running in training mode with batch size 24 -> skewed statistics -> accuracy drops right at the start of phase 2).
print("\n=== Phase 2: Fine-tuning last blocks of EfficientNetV2-S ===")

# EfficientNetV2-S: the last stage is block6a ... block6o (15 blocks).
# Start with the last 5 blocks + top_conv; if it still does not improve, extend to "block6" (the whole stage).
UNFREEZE_PREFIXES = tuple(f"block6{c}" for c in "klmno") + ("top_conv",)

base_model.trainable = True
n_open = 0
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False          # always keep BN frozen (runs in inference mode)
    elif layer.name.startswith(UNFREEZE_PREFIXES):
        layer.trainable = True
        n_open += 1
    else:
        layer.trainable = False

n_weights = sum(int(np.prod(w.shape)) for w in base_model.trainable_weights)
print(f"Unfrozen backbone layers: {n_open}/{len(base_model.layers)} "
      f"({n_weights:,} trainable params in backbone)")

Model.compile(
    optimizer=AdamW(learning_rate=PHASE2_LR, weight_decay=0.005, clipnorm=1.0),
    loss=focal_loss(gamma=2.0, alpha=0.25),
    metrics=['accuracy']
)

history_phase2 = Model.fit(
    train_gen,
    validation_data=valid_gen,
    epochs=PHASE2_EPOCHS,
    # in the previous run, EarlyStopping on val_loss rolled back to the first epoch of phase 2 and discarded the later accuracy gains.
    callbacks=make_callbacks(2, PHASE2_LR, es_patience=12, lr_patience=5, min_lr=1e-7,
                             monitor='val_accuracy'),
    class_weight=class_weights_dict
)

phase2_val = Model.evaluate(valid_gen, verbose=0)   # best weights of phase 2 already restored
print(f"Phase 2 best -> val_loss={phase2_val[0]:.4f}, val_acc={phase2_val[1]:.4f}")

# [FIX 6] Choose the better phase on VALIDATION (without looking at test).
if phase2_val[1] >= phase1_val[1]:
    print(f"-> Using PHASE 2 model (+{(phase2_val[1]-phase1_val[1])*100:.2f}% val acc)")
else:
    print(f"-> Phase 2 did not improve ({(phase2_val[1]-phase1_val[1])*100:.2f}%), using PHASE 1 model")
    Model.load_weights('best_phase1_loss.keras')

# Combine histories
history = {}
for key in history_phase1.history.keys():
    history[key] = history_phase1.history[key] + history_phase2.history[key]

# Load best weights from phase 1 (prefer val_loss)
#print("\nLoading best weights from phase 1 (val_loss)...")

# ────────────────────────────────────────────────
# Plot Learning Curves
# ────────────────────────────────────────────────
# Plot Phase 1
plt.figure(figsize=(14, 10))

plt.subplot(2, 2, 1)
plt.plot(history_phase1.history['accuracy'], label='Train Acc (Phase 1)')
plt.plot(history_phase1.history['val_accuracy'], label='Val Acc (Phase 1)')
plt.title('Phase 1 - Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(history_phase1.history['loss'], label='Train Loss (Phase 1)')
plt.plot(history_phase1.history['val_loss'], label='Val Loss (Phase 1)')
plt.title('Phase 1 - Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Plot full training (Phase 1 + Phase 2)
plt.subplot(2, 2, 3)
plt.plot(history['accuracy'], label='Train Acc (Full)')
plt.plot(history['val_accuracy'], label='Val Acc (Full)')
plt.axvline(x=len(history_phase1.history['accuracy']), color='r', linestyle='--', label='Start Phase 2')
plt.title('Full Training - Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(2, 2, 4)
plt.plot(history['loss'], label='Train Loss (Full)')
plt.plot(history['val_loss'], label='Val Loss (Full)')
plt.axvline(x=len(history_phase1.history['loss']), color='r', linestyle='--', label='Start Phase 2')
plt.title('Full Training - Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('results_plots/learning_curves_combined.png', dpi=300, bbox_inches='tight')
plt.show()

# ────────────────────────────────────────────────
# Evaluation + TTA + All plots
# ────────────────────────────────────────────────
# so that comparing Val and Test is fair. Test is used only for reporting, not for tuning the model.
print("\n=== Final Evaluation ===")
train_eval_gen = data_valid_gen.flow_from_dataframe(       # train WITHOUT augmentation
    df_train, x_col='filepath', y_col='label',
    target_size=IMG_SIZE, class_mode='categorical', shuffle=False, batch_size=BATCHSIZE
)
test_gen = data_test_gen.flow_from_dataframe(               # recreate in case df_test was deduplicated
    df_test, x_col='filepath', y_col='label',
    target_size=IMG_SIZE, class_mode='categorical', shuffle=False, batch_size=BATCHSIZE
)

def acc_of(probs, gen):
    return np.mean(np.argmax(probs, axis=1) == gen.classes)

results = {}
for name, gen, df in [("Train", train_eval_gen, df_train),
                      ("Val", valid_gen, df_val),
                      ("Test", test_gen, df_test)]:
    gen.reset()
    p_plain = Model.predict(gen, steps=len(gen), verbose=0)
    acc_plain = acc_of(p_plain, gen)
    acc_tta = acc_of(tta_predict(Model, df=df), gen) if name != "Train" else np.nan
    results[name] = (acc_plain, acc_tta)

print(f"\n{'Set':<6} {'Acc (no TTA)':>13} {'Acc (TTA)':>10}")
for name, (a, t) in results.items():
    print(f"{name:<6} {a:>13.4f} {t:>10.4f}")

y_pred_tta = tta_predict(Model, df=df_test)
y_pred_classes = np.argmax(y_pred_tta, axis=1)
y_true = test_gen.classes

test_acc = np.mean(y_pred_classes == y_true)
print(f"\nTest Accuracy (TTA 5 runs): {test_acc:.4f}")

print("\nClassification Report (TTA):")
print(classification_report(y_true, y_pred_classes, target_names=labels, digits=4))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title(f'Confusion Matrix (Test Acc: {test_acc:.4f})')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('results_plots/confusion_matrix.png', dpi=400, bbox_inches='tight')
plt.show()

# Normalized CM (Recall)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(12, 10))
sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title(f'Normalized Confusion Matrix (Recall per Class)\nTest Acc: {test_acc:.4f}')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('results_plots/confusion_matrix_normalized.png', dpi=400, bbox_inches='tight')
plt.show()

# ROC Curve
y_true_bin = label_binarize(y_true, classes=range(NUM_CLASSES))
fpr, tpr, roc_auc = {}, {}, {}

for i in range(NUM_CLASSES):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_tta[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

all_fpr = np.unique(np.concatenate([fpr[i] for i in range(NUM_CLASSES)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(NUM_CLASSES):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= NUM_CLASSES

fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

plt.figure(figsize=(10, 8))
colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red', 'purple', 'brown', 'pink', 'gray', 'olive'])
for i, color in zip(range(NUM_CLASSES), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f'{labels[i]} (AUC = {roc_auc[i]:.3f})')
plt.plot(fpr["macro"], tpr["macro"], color='navy', linestyle='--', lw=3,
         label=f'Macro Avg (AUC = {roc_auc["macro"]:.3f})')
plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-class ROC Curve (TTA)')
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig('results_plots/roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# Precision-Recall Curve
plt.figure(figsize=(10, 8))
for i, color in zip(range(NUM_CLASSES), colors):
    precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_pred_tta[:, i])
    ap = average_precision_score(y_true_bin[:, i], y_pred_tta[:, i])
    plt.plot(recall, precision, color=color, lw=2, label=f'{labels[i]} (AP = {ap:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Multi-class Precision-Recall Curve (TTA)')
plt.legend(loc="lower left")
plt.grid(True)
plt.tight_layout()
plt.savefig('results_plots/precision_recall_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# ────────────────────────────────────────────────
# Save model
# ────────────────────────────────────────────────
Model.save('DuriFormerSC_final.keras')
print("Model saved: DuriFormerSC_final.keras")

# ────────────────────────────────────────────────
# SEGMENTATION FUNCTION (DeepLabV3)
# ────────────────────────────────────────────────
def segment_image(img_array):
    model_url = "https://tfhub.dev/tensorflow/deeplabv3mnv2/pascal/1"
    try:
        segmentation_model = hub.load(model_url)
    except Exception as e:
        print("Warning: Could not load DeepLabV3 model. Returning original image.", e)
        return img_array

    img_resized = tf.image.resize(img_array, (513, 513))
    img_norm = img_resized / 255.0
    img_norm = tf.expand_dims(img_norm, 0)

    output = segmentation_model(img_norm)
    logits = output['default']
    mask = tf.argmax(logits, axis=-1)[0]
    foreground_mask = tf.where(mask > 0, 1.0, 0.0)
    foreground_mask = tf.expand_dims(foreground_mask, -1)
    mask_resized = tf.image.resize(foreground_mask, IMG_SIZE)

    masked_img = img_array * mask_resized.numpy()
    return masked_img.astype(np.float32)

# ────────────────────────────────────────────────
# PREDICT FUNCTIONS
# ────────────────────────────────────────────────
def predict(img_path, model=Model, class_dict=class_dict, img_size=IMG_SIZE):
    labels = list(class_dict.keys())
    img = Image.open(img_path).convert('RGB')
    resized_img = img.resize(img_size)
    img_array = np.array(resized_img, dtype=np.float32)
    img_array = custom_preprocess(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    probs = model.predict(img_array)[0]

    plt.figure(figsize=(12, 8))
    plt.subplot(2, 1, 1)
    plt.imshow(resized_img)
    plt.title("Input Image")
    plt.axis('off')

    plt.subplot(2, 1, 2)
    bars = plt.barh(labels, probs)
    plt.xlabel('Probability')
    plt.title('Class Probabilities')
    plt.bar_label(bars, fmt='%.4f')
    plt.xlim(0, 1.05)
    plt.tight_layout()
    plt.show()

    top_idx = np.argmax(probs)
    print(f"Predicted class: {labels[top_idx]} (Probability: {probs[top_idx]:.4f})")
    return labels[top_idx], probs[top_idx]


def predict2(img_path, model=Model, class_dict=class_dict, use_segmentation=False):
    labels = list(class_dict.keys())
    original_img = Image.open(img_path).convert('RGB')
    img_array = np.array(original_img.resize(IMG_SIZE), dtype=np.float32)

    if use_segmentation:
        print("Applying DeepLabV3 segmentation...")
        masked_array = segment_image(img_array)
    else:
        masked_array = img_array

    processed_array = custom_preprocess(masked_array)
    processed_array = np.expand_dims(processed_array, axis=0)

    probs = model.predict(processed_array)[0]

    plt.figure(figsize=(14, 7))
    plt.subplot(1, 2, 1)
    plt.imshow(original_img.resize(IMG_SIZE))
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(masked_array.astype(np.uint8) if use_segmentation else original_img.resize(IMG_SIZE))
    plt.title('Masked Image (DeepLabV3)' if use_segmentation else 'No Segmentation')
    plt.axis('off')
    plt.show()

    plt.figure(figsize=(10, 6))
    bars = plt.barh(labels, probs)
    plt.xlabel('Probability')
    plt.title('Predicted Probabilities')
    plt.bar_label(bars, fmt='%.4f')
    plt.xlim(0, 1.05)
    plt.tight_layout()
    plt.show()

    top_idx = np.argmax(probs)
    print(f"Predicted class: {labels[top_idx]} (Probability: {probs[top_idx]:.4f})")
    return labels[top_idx], probs[top_idx]


# ────────────────────────────────────────────────
# Usage example (uncomment to test after training is done)
# ────────────────────────────────────────────────
predict(df_test.filepath.iloc[0])   # example: first image of the Test set
#predict2(df_test.filepath.iloc[0], use_segmentation=False)
# predict2(df_test.filepath.iloc[0], use_segmentation=True)

end_time = datetime.now()
print("End time:", end_time.strftime("%Y-%m-%d %H:%M:%S"))
print("Duration:", (end_time - start_time).total_seconds() / 60, "minutes")