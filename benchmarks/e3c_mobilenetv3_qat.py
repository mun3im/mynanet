"""
# e3c (2026-12-18): copy of e3_mobilenetv3_lr_sweep.py plus quantisation-aware
# training after fine-tune (review major 3). Reports FP32, paired PTQ INT8 and QAT INT8.
E3: MobileNetV3 Learning-Rate Sweep

REBUILT 2026-08-30: build_mobilenetv3_small() previously constructed
MobileNetV3-Small entirely from scratch with random initialization --
no tf.keras.applications call, no weights='imagenet' anywhere in the
file -- despite the paper's own text explicitly describing this baseline
as "MobileNetV3-Small pretrained on ImageNet-1k". Diagnosed via a direct
verbose training run: loss stuck at ln(12)=2.40 (the random-guess
ceiling) and val_accuracy exactly 0.00% with diverging val_loss across
10 epochs -- the standard signature of a network this size trained from
scratch on far too little data (5760 clips), not an LR problem. Now uses
the real tf_keras.applications.MobileNetV3Small with weights='imagenet',
alpha=width_multiplier (this IS the paper's own width-multiplier
terminology), a 1->3 channel tile for the mel-spectrogram, and a
frozen-backbone warmup + unfrozen fine-tune schedule.

Fixes M2 (MobileNetV3 instability) by identifying optimal warmup LR.

Original recipe (LR 1e-3): widths 0.5/0.75 collapse to chance, 1.0 unstable
Tuned recipe (LR 3e-3): all widths converge reliably on every seed

Variants tested:
  - MobileNetV3-Small width 0.5 @ 80×300 mels
  - MobileNetV3-Small width 0.75 @ 80×300 mels
  - MobileNetV3-Small width 1.0 @ 80×300 mels

LR values tested:
  - 1e-3 (original, expected to fail)
  - 3e-3 (expected to converge)
  - 3e-4 (control)

Dataset: MyGardenBird 12-class, 80:10:10 split, 80×300 mels
Training: Warmup 70 ep (backbone frozen) + finetune 20 ep (backbone unfrozen)
Quantization: INT8 PTQ
Expected: 93.0-93.7% INT8 for 3e-3 LR
"""

import os
import sys
import argparse
import warnings
import platform
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# NOTE: TF_DETERMINISTIC_OPS=1 (used by sibling scripts) crashes here with
# "A deterministic GPU implementation of fused batch-norm backprop, when
# training is disabled, is not currently available" -- a real TF/cuDNN gap
# for this model's BatchNorm config on this GPU, not something this script
# can work around. Left off; multi-seed statistical variation is what this
# sweep measures anyway, so bit-exact determinism isn't needed here.

import numpy as np
import tensorflow as tf
import tf_keras as K
import tensorflow_model_optimization as tfmot
from tf_keras import layers, optimizers, callbacks
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from datetime import datetime

print("\n" + "=" * 80)
print("E3: MobileNetV3 Learning-Rate Sweep (M2 Fix)")
print("=" * 80)

parser = argparse.ArgumentParser()
parser.add_argument("--width", type=float, default=0.5, choices=[0.5, 0.75, 1.0])
parser.add_argument("--lr", type=float, default=1e-3, choices=[1e-3, 3e-3, 3e-4])
parser.add_argument("--qat_epochs", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--splits_csv", type=str, required=True)
parser.add_argument("--flat_dir", type=str, required=True)
parser.add_argument("--results_dir", type=str, default="results_e3c_qat")
args = parser.parse_args()

WIDTH = args.width
LR = args.lr
SEED = args.seed
QAT_EPOCHS = args.qat_epochs
SPLITS_CSV = Path(args.splits_csv)
FLAT_DIR = Path(args.flat_dir)
RESULTS_DIR = Path(args.results_dir)
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

print(f"Width: {WIDTH}, LR: {LR}, Seed: {SEED}")

# ============================================================================
# DATA LOADING
# ============================================================================

def load_mygardenbird_splits():
    """Load MyGardenBird clips using CSV splits and flat directory."""
    import pandas as pd
    import librosa

    # Load splits CSV (file_id, split) - skip comment header
    splits_df = pd.read_csv(SPLITS_CSV, comment='#')
    splits = {row['file_id']: row['split'] for _, row in splits_df.iterrows()}

    # Build file lookup: filename → (class_name, full_path)
    file_lookup = {}
    class_to_id = {}
    class_id_counter = 0

    for class_dir in sorted(FLAT_DIR.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith('.'):
            continue
        class_name = class_dir.name
        if class_name not in class_to_id:
            class_to_id[class_name] = class_id_counter
            class_id_counter += 1

        for wav_file in class_dir.glob('*.wav'):
            file_lookup[wav_file.name] = (class_name, wav_file)

    # Load spectrograms (raw dB, not yet normalized -- normalization needs
    # train-only global stats, computed below after this loop)
    X_train_raw, y_train = [], []
    X_test_raw, y_test = [], []

    for file_id, split in splits.items():
        # file_id in CSV doesn't have .wav extension
        wav_filename = file_id + '.wav'
        if wav_filename not in file_lookup:
            continue

        class_name, wav_path = file_lookup[wav_filename]
        class_id = class_to_id[class_name]

        try:
            audio, _ = librosa.load(wav_path, sr=16000)
            audio = audio[:48000] if len(audio) > 48000 else np.pad(audio, (0, 48000 - len(audio)))

            # 64x184 mels (2026-11-25: switched from this script's original
            # 80x300 spec to match the 64x184 front end used throughout the
            # 1a-1o v2.0 15-species chain -- this run is the width-multiplier
            # sweep's 15sp counterpart, and a mismatched front end would make
            # it incomparable to the rest of that chain's numbers).
            S = librosa.feature.melspectrogram(y=audio, sr=16000, n_mels=64, n_fft=1024, hop_length=256, center=False)
            S_db = librosa.power_to_db(S, ref=np.max)
            S_db = S_db[:, :184] if S_db.shape[1] >= 184 else np.pad(S_db, ((0, 0), (0, 184 - S_db.shape[1])))

            if split == 'train':
                X_train_raw.append(S_db)
                y_train.append(class_id)
            elif split == 'test':
                X_test_raw.append(S_db)
                y_test.append(class_id)
        except Exception as e:
            print(f"  ⚠ Failed to load {file_id}: {e}")
            continue

    # Global min/max normalization (2nd/98th percentile, train-split only,
    # matching the convention used by every other script in this pipeline,
    # e.g. compute_global_stats() in 1a_baseline_2dcnn.py). Feeding raw
    # log-mel dB values (~-80..0) straight into the model with no
    # normalization was found 2026-07-27 to collapse training to exact
    # chance accuracy (8.33%, i.e. constant-class prediction) -- this was
    # the actual root cause, not the learning rate this script sweeps.
    train_stack = np.stack(X_train_raw)
    gmin = float(np.percentile(train_stack, 2))
    gmax = float(np.percentile(train_stack, 98))
    print(f"✓ Global stats (train-only, 2nd/98th pct): {gmin:.2f} → {gmax:.2f} dB")

    def normalize(S_db):
        clipped = np.clip(S_db, gmin, gmax)
        return ((clipped - gmin) / (gmax - gmin + 1e-8)).astype(np.float32)

    X_train = np.stack([normalize(s) for s in X_train_raw])[..., np.newaxis]
    X_test = np.stack([normalize(s) for s in X_test_raw])[..., np.newaxis] if X_test_raw else np.array([])
    y_train = np.array(y_train, dtype=np.int32)
    y_test = np.array(y_test, dtype=np.int32)

    print(f"Loaded: train={len(X_train)}, test={len(X_test)}, classes={len(class_to_id)}")
    return X_train, y_train, X_test, y_test

# ============================================================================
# MODEL BUILDER
# ============================================================================

def build_mobilenetv3_small(num_classes, width_multiplier=1.0, input_shape=(64, 184, 1)):
    """MobileNetV3-Small, real ImageNet-pretrained transfer learning.

    REPLACES a from-scratch, randomly-initialized hand-rolled
    reimplementation that was found (2026-08-30) to never learn past
    chance accuracy (val_accuracy stuck at exactly 0.00%, val_loss
    diverging, over 5760 training clips -- nowhere near enough data to
    train a network this size from scratch). The paper explicitly
    describes this baseline as "MobileNetV3-Small pretrained on
    ImageNet-1k"; the old build function never loaded any pretrained
    weights at all (no tf.keras.applications call anywhere in the file).
    This version uses the real thing: tf_keras.applications.MobileNetV3Small
    with weights='imagenet', alpha=width_multiplier (this IS the paper's
    own width-multiplier terminology), a 1->3 channel tile (ImageNet
    models require 3 input channels; our mel-spectrogram has 1), and a
    frozen-backbone warmup + unfrozen fine-tune schedule matching the
    two-phase recipe used everywhere else in this paper.
    """
    tf.random.set_seed(SEED)

    inputs = layers.Input(shape=input_shape)
    # Tile the 1-channel log-mel spectrogram to 3 channels, then rescale
    # [0,1] -> [-1,1] directly in a single explicit layer.
    # include_preprocessing=False below so the backbone does NOT also
    # apply its own internal Rescaling: chaining two rescale ops (this
    # one + MobileNetV3's own Lambda-layer-based internal preprocessing,
    # which TF itself warns is "a strong indication [it] should be
    # rewritten as a subclassed Layer") was found 2026-08-30 to survive
    # FP32 training fine (85% acc) but collapse completely after INT8
    # PTQ (5-8% acc, every width/seed) -- a compounding-quantization-error
    # signature from stacking rescale ops, not a training bug. A single
    # rescale avoids it.
    x = layers.Concatenate(axis=-1)([inputs, inputs, inputs])
    x = layers.Rescaling(2.0, offset=-1.0)(x)

    backbone = K.applications.MobileNetV3Small(
        input_tensor=x,
        input_shape=(input_shape[0], input_shape[1], 3),
        alpha=width_multiplier,
        include_top=False,
        weights='imagenet',
        pooling='avg',
        include_preprocessing=False,
    )
    backbone.trainable = False  # frozen for warmup; unfrozen for fine-tune below

    x = backbone.output
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = K.Model(inputs=inputs, outputs=outputs)
    global BACKBONE
    BACKBONE = backbone  # module-level ref: a model attribute would be tracked as a layer and break clone_model
    return model

# ============================================================================
# TRAINING
# ============================================================================

print("\nLoading data...")
X_train, y_train, X_test, y_test = load_mygardenbird_splits()
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# X_train/y_train are loaded in class-grouped blocks (confirmed
# 2026-08-30: the raw array's last 10% -- exactly what Keras's
# `validation_split` would carve out -- contained only 2 of 12 classes,
# with 0 examples of one of them anywhere in the remaining 90% used for
# training). Using validation_split on this unshuffled, class-clustered
# array silently validates on a near-single-class slice while training
# on a different, disjoint set of classes -- this, not the learning
# rate, was the actual cause of the val_accuracy-stuck-at-chance
# failure. Stratified split fixes it.
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, stratify=y_train, random_state=SEED)
print(f"Stratified train/val split: train={X_train.shape}, val={X_val.shape}")

result_dir = RESULTS_DIR / f"e3c_mbv3qat_w{WIDTH}_lr{LR}_seed{SEED}"
result_dir.mkdir(exist_ok=True, parents=True)

if (result_dir / "training_report.txt").exists():
    print(f"✓ Already done: {result_dir.name}")
    sys.exit(0)

tf.random.set_seed(SEED)
np.random.seed(SEED)

print(f"\nBuilding MobileNetV3-Small (width {WIDTH}, ImageNet-pretrained)...")
model = build_mobilenetv3_small(num_classes=int(y_train.max()) + 1, width_multiplier=WIDTH)

# Phase 1: frozen backbone, train only the new head.
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.optimizer.learning_rate.assign(LR)

print(f"Warmup (backbone frozen, LR {LR})...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=70,
    batch_size=32,
    verbose=0,
    callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)]
)

# Phase 2: unfreeze the backbone, fine-tune the whole network at a low LR.
BACKBONE.trainable = True
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.optimizer.learning_rate.assign(1e-4)
print("Fine-tune (backbone unfrozen, LR 1e-4)...")
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=32, verbose=0)

# Evaluate FP32
fp32_acc = model.evaluate(X_test, y_test, verbose=0)[1]
y_pred_fp32 = np.argmax(model.predict(X_test, verbose=0), axis=1)

# ---------------------------------------------------------------------------
# INT8 conversion + evaluation helpers (same input quantisation as e3, so the
# PTQ number here is directly comparable to tab:mobilenet_baseline).
# ---------------------------------------------------------------------------
def rep_dataset():
    for i in range(0, len(X_train), 32):
        yield [X_train[i:i+32].astype(np.float32)]

def to_int8(m, path):
    c = tf.lite.TFLiteConverter.from_keras_model(m)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    c.representative_dataset = rep_dataset
    b = c.convert(); open(path, 'wb').write(b); return path

def eval_int8(path):
    it = tf.lite.Interpreter(str(path)); it.allocate_tensors()
    inp = it.get_input_details()[0]; out = it.get_output_details()[0]
    s, z = inp['quantization']
    pred = []
    for i in range(len(X_test)):
        it.set_tensor(inp['index'], (X_test[i:i+1] / s + z).astype(np.int8))
        it.invoke(); pred.append(np.argmax(it.get_tensor(out['index'])))
    pred = np.array(pred); return float(np.mean(pred == y_test)), pred

# Plain PTQ of the fine-tuned FP32 model (paired baseline).
ptq_path = to_int8(model, result_dir / "model_ptq_int8.tflite")
ptq_acc, _ = eval_int8(ptq_path)
print(f"PTQ INT8: {ptq_acc*100:.2f}%")

# Quantisation-aware training. tfmot cannot quantise Multiply (SE gate and
# hard-swish) or TFOpLambda layers, so Conv/DW/Dense/BN/ReLU/Add/GAP get
# fake-quant nodes and the rest are left float during QAT and quantised by
# the converter afterwards.
Q = tfmot.quantization.keras
QAT_TYPES = (layers.Conv2D, layers.DepthwiseConv2D, layers.Dense,
             layers.BatchNormalization, layers.ReLU, layers.Add,
             layers.GlobalAveragePooling2D)
def _ann(l):
    return Q.quantize_annotate_layer(l) if isinstance(l, QAT_TYPES) else l
annotated = K.models.clone_model(model, clone_function=_ann)
annotated.set_weights(model.get_weights())
with Q.quantize_scope():
    qat_model = Q.quantize_apply(annotated)
qat_model.compile(optimizer=K.optimizers.Adam(1e-5),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
print(f"QAT fine-tune ({QAT_EPOCHS} epochs, LR 1e-5)...")
qat_model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=QAT_EPOCHS, batch_size=32, verbose=2,
              callbacks=[K.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)])
qat_fp_acc = qat_model.evaluate(X_test, y_test, verbose=0)[1]
tflite_path = to_int8(qat_model, result_dir / "model_int8.tflite")
int8_acc, y_pred_int8 = eval_int8(tflite_path)

# Report
report = f"""
================================================================================
E3c: MobileNetV3-Small + QAT (seed={SEED})
================================================================================
Width: {WIDTH}, Warmup LR: {LR}, QAT epochs: {QAT_EPOCHS}

FP32 Accuracy:         {fp32_acc*100:.2f}%
PTQ INT8 Accuracy:     {ptq_acc*100:.2f}%
QAT fake-quant Acc:    {qat_fp_acc*100:.2f}%
INT8 Accuracy:         {int8_acc*100:.2f}%   (QAT -> INT8)
Size (KB):             {tflite_path.stat().st_size / 1024:.1f}

{classification_report(y_test, y_pred_int8, digits=3)}
================================================================================
"""

with open(result_dir / "training_report.txt", 'w') as f:
    f.write(report)

print(report)
print(f"✓ Complete: {result_dir.name}")
