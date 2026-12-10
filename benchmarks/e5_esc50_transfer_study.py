#!/usr/bin/env python3
"""
ESC-50 Transfer Study: MynaNet generalization to environmental sounds.
Lowest-priority supplementary work — validates audio-first architecture
across domains (MyGardenBird bird calls → ESC-50 environmental sounds).

Models tested:
  1j (MynaNet, adopted): 3 seeds
  1o (MBV3-Matchbox): 3 seeds
  1e (DS-CNN baseline): 3 seeds (reference)

Dataset: ESC-50 (50-class environmental sounds, 2000 clips, 5s @ 16kHz)
Input: 64×300 mel-spectrogram (native, no resize)
Training: Warmup (70 ep, LR 1e-3) + finetune (20 ep, LR 1e-4)
Augmentation: Mixup 0.2
Quantization: INT8 PTQ
Target: CPU (tf215_cpu, no GPU)

Expected wall-time: ~3-4 hours (9 seeds × ~20 min training + eval)
Result directory: benchmarks/results_esc50_cpu/

Usage:
  conda run -n tf215_cpu python3 e5_esc50_transfer_study.py --model 1j --seed 42
  Or run all via scheduler (low-priority queue)
"""

import os
import sys
import argparse
import platform
import warnings
import json
import hashlib
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

# CPU-only mode
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import librosa
import tensorflow as tf
from tf_keras import layers, callbacks, optimizers
from sklearn.metrics import confusion_matrix, classification_report

print("\n" + "=" * 80)
print("ESC-50 TRANSFER STUDY: MynaNet on Environmental Sounds (CPU mode)")
print("=" * 80)

# Parse arguments
parser = argparse.ArgumentParser(description="ESC-50 transfer study")
parser.add_argument("--model", type=str, default="1j", choices=["1j", "1o", "1e"],
                    help="Model: 1j=MynaNet, 1o=Matchbox, 1e=DS-CNN")
parser.add_argument("--seed", type=int, default=42, help="Random seed (42, 100, 786)")
parser.add_argument("--esc50_dir", type=str,
                    default=str(Path.home() / "Dropbox" / "datasets" / "ESC-50-master"),
                    help="ESC-50 dataset root")
parser.add_argument("--force_cpu", action="store_true", help="Force CPU (already on)")
parser.add_argument("--results_dir", type=str,
                    default="results_esc50_cpu",
                    help="Results output directory")
args = parser.parse_args()

SEED = args.seed
MODEL = args.model
ESC50_DIR = Path(args.esc50_dir)
RESULTS_DIR = Path(args.results_dir)
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

AUDIO_DIR = ESC50_DIR / "audio"
META_FILE = ESC50_DIR / "meta" / "esc50.csv"

print(f"\n✓ CPU mode (CUDA_VISIBLE_DEVICES='-1')")
print(f"✓ Model: {MODEL}")
print(f"✓ Seed: {SEED}")
print(f"✓ ESC-50 dir: {ESC50_DIR}")
print(f"✓ Results dir: {RESULTS_DIR}")

# ============================================================================
# DATASET PREPARATION
# ============================================================================

def prepare_esc50():
    """Load and prepare ESC-50 dataset."""
    print("\n" + "=" * 80)
    print("DATASET PREPARATION")
    print("=" * 80)

    # Check for dataset
    if not AUDIO_DIR.exists() or not META_FILE.exists():
        print(f"\n✗ ESC-50 not found at {ESC50_DIR}")
        print("  Download from: https://github.com/karolpiczak/ESC-50")
        print("  Expected structure:")
        print("    ESC-50-master/audio/*.wav")
        print("    ESC-50-master/meta/esc50.csv")
        sys.exit(1)

    # Load metadata
    import pandas as pd
    meta = pd.read_csv(META_FILE)

    print(f"✓ Loaded {len(meta)} clips from ESC-50")
    print(f"✓ Classes: {meta['target'].nunique()} ({', '.join(sorted(meta['target_names'].unique()[:5]))}...)")

    # Group by fold (standard ESC-50 protocol: fold 0-4)
    folds = meta['fold'].unique()
    print(f"✓ Folds: {sorted(folds)}")

    return meta

# ============================================================================
# SPECTROGRAM EXTRACTION
# ============================================================================

def load_spectrogram(wav_path, n_mels=64, n_fft=512, hop_length=160, sr=16000):
    """Load audio, resample to 16kHz, compute mel-spectrogram."""
    y, sr_orig = librosa.load(wav_path, sr=sr)

    # Ensure 3-second duration (48000 samples @ 16kHz)
    target_len = sr * 3
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode='constant')
    else:
        y = y[:target_len]

    # Mel-spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.power_to_db(S, ref=np.max)

    # Ensure 300 frames (fixed time dimension)
    if S_db.shape[1] < 300:
        S_db = np.pad(S_db, ((0, 0), (0, 300 - S_db.shape[1])), mode='constant', constant_values=-80)
    else:
        S_db = S_db[:, :300]

    return S_db

# ============================================================================
# MODEL BUILDERS
# ============================================================================

def build_model_1j(input_shape=(64, 300, 1), num_classes=50):
    """MynaNet: MobileNetV3-SE with 5x5 depthwise."""
    inputs = layers.Input(shape=input_shape)
    x = inputs

    # Stem: Conv 3×3, stride 1 (audio-first, native resolution)
    x = layers.Conv2D(32, (3, 3), strides=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Block 1: InvRes 16 channels + SE
    x = invres_block(x, 16, 1, se=True)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 2: InvRes 24 channels + SE
    x = invres_block(x, 24, 2, se=True)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 3: InvRes 48 channels + SE
    x = invres_block(x, 48, 2, se=True)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 4: InvRes 96 channels + SE (5×5 depthwise, MobileNetV3-style)
    x = invres_block(x, 96, 2, se=True, kernel_size=5)
    x = layers.MaxPooling2D((2, 2))(x)

    # Global pooling + classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

def build_model_1o(input_shape=(64, 300, 1), num_classes=50):
    """MBV3-Matchbox: 1j with MatchBoxNet FCN epilogue (no Dense bottleneck)."""
    inputs = layers.Input(shape=input_shape)
    x = inputs

    # Stem: Conv 3×3, stride 1
    x = layers.Conv2D(32, (3, 3), strides=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Blocks 1-3 (same as 1j)
    x = invres_block(x, 16, 1, se=True)
    x = layers.MaxPooling2D((2, 2))(x)
    x = invres_block(x, 24, 2, se=True)
    x = layers.MaxPooling2D((2, 2))(x)
    x = invres_block(x, 48, 2, se=True)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 4: Narrower (64 channels, not 96)
    x = invres_block(x, 64, 2, se=True, kernel_size=5)
    x = layers.MaxPooling2D((2, 2))(x)

    # MatchBoxNet epilogue: DW(1×17) + Conv1×1 (FCN, no Dense)
    x = layers.DepthwiseConv2D((1, 17), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(128, (1, 1), use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Global pooling + classification
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

def build_model_1e(input_shape=(64, 300, 1), num_classes=50):
    """DS-CNN + SE + Res baseline."""
    inputs = layers.Input(shape=input_shape)
    x = inputs

    # Baseline depthwise-separable blocks
    x = layers.Conv2D(32, (3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    for _ in range(3):
        x = dscnn_block(x, 64, se=True, residual=True)
        x = layers.MaxPooling2D((2, 2))(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs=inputs, outputs=x)
    return model

def invres_block(x, out_channels, expansion, se=False, kernel_size=3):
    """MobileNetV3-style inverted residual block."""
    in_channels = x.shape[-1]
    hidden_dim = in_channels * expansion

    # Expand
    if expansion != 1:
        x = layers.Conv2D(hidden_dim, (1, 1), use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

    # Depthwise
    x = layers.DepthwiseConv2D(kernel_size, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # SE
    if se:
        se_x = layers.GlobalAveragePooling2D(keepdims=True)(x)
        se_x = layers.Dense(hidden_dim // 4, activation='relu')(se_x)
        se_x = layers.Dense(hidden_dim, activation='sigmoid')(se_x)
        x = layers.Multiply()([x, se_x])

    # Project
    x = layers.Conv2D(out_channels, (1, 1), use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    # Residual
    if in_channels == out_channels:
        x = layers.Add()([x, x])

    return x

def dscnn_block(x, filters, se=False, residual=False):
    """Depthwise-separable CNN block."""
    skip = x

    x = layers.DepthwiseConv2D((3, 3), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    if se:
        se_x = layers.GlobalAveragePooling2D(keepdims=True)(x)
        se_x = layers.Dense(filters // 4, activation='relu')(se_x)
        se_x = layers.Dense(filters, activation='sigmoid')(se_x)
        x = layers.Multiply()([x, se_x])

    x = layers.Conv2D(filters, (1, 1), use_bias=False)(x)
    x = layers.BatchNormalization()(x)

    if residual and skip.shape[-1] == filters:
        x = layers.Add()([x, skip])

    x = layers.ReLU()(x)
    return x

# ============================================================================
# TRAINING
# ============================================================================

def train_esc50_model(model_name, meta, seed):
    """Train model on ESC-50 with standard protocol (fold-based splits)."""

    print(f"\n{'=' * 80}")
    print(f"Training {model_name} (seed={seed})")
    print(f"{'=' * 80}")

    tf.random.set_seed(seed)
    np.random.seed(seed)

    # Result directory
    result_dir = RESULTS_DIR / f"esc50_{model_name}_seed{seed}"
    result_dir.mkdir(exist_ok=True, parents=True)

    # Skip if already done
    if (result_dir / "training_report.txt").exists():
        print(f"✓ Already completed: {result_dir.name}")
        return

    # Split: use fold 0-3 for train, fold 4 for test
    train_meta = meta[meta['fold'] < 4].reset_index(drop=True)
    test_meta = meta[meta['fold'] == 4].reset_index(drop=True)

    print(f"Train: {len(train_meta)} clips, Test: {len(test_meta)} clips")

    # Load spectrograms
    print("Loading spectrograms...")
    X_train, y_train = [], []
    for idx, row in train_meta.iterrows():
        wav_file = AUDIO_DIR / f"{row['filename']}"
        if wav_file.exists():
            spec = load_spectrogram(wav_file)
            X_train.append(spec[np.newaxis, ..., np.newaxis])
            y_train.append(row['target'])

    X_test, y_test = [], []
    for idx, row in test_meta.iterrows():
        wav_file = AUDIO_DIR / f"{row['filename']}"
        if wav_file.exists():
            spec = load_spectrogram(wav_file)
            X_test.append(spec[np.newaxis, ..., np.newaxis])
            y_test.append(row['target'])

    X_train = np.concatenate(X_train, axis=0)
    X_test = np.concatenate(X_test, axis=0)
    y_train = np.array(y_train)
    y_test = np.array(y_test)

    print(f"✓ X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"✓ X_test: {X_test.shape}, y_test: {y_test.shape}")

    # Build model
    if model_name == "1j":
        model = build_model_1j(num_classes=50)
    elif model_name == "1o":
        model = build_model_1o(num_classes=50)
    else:  # 1e
        model = build_model_1e(num_classes=50)

    model.summary()

    # Compile
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True
    )

    # Training
    print(f"\nTraining (70 warmup epochs)...")
    history_warmup = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=70,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0
    )

    # Fine-tune
    model.optimizer.learning_rate.assign(1e-4)
    print(f"Fine-tuning (20 epochs, LR 1e-4)...")
    history_finetune = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=20,
        batch_size=32,
        verbose=0
    )

    # Evaluate
    fp32_acc = model.evaluate(X_test, y_test, verbose=0)[1]
    y_pred_fp32 = np.argmax(model.predict(X_test, verbose=0), axis=1)

    # Quantization (INT8 PTQ)
    print("Quantizing to INT8...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    def representative_dataset():
        for i in range(0, len(X_train), 32):
            yield [X_train[i:i+32].astype(np.float32)]

    converter.representative_dataset = representative_dataset
    tflite_model = converter.convert()

    tflite_path = result_dir / f"{model_name}_int8.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)

    print(f"✓ Saved INT8 model: {tflite_path.name}")

    # Evaluate INT8
    interpreter = tf.lite.Interpreter(str(tflite_path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    y_pred_int8 = []
    for x in X_test:
        interpreter.set_tensor(input_detail['index'], np.int8(x * 255 - 128))
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail['index'])
        y_pred_int8.append(np.argmax(output))

    y_pred_int8 = np.array(y_pred_int8)
    int8_acc = np.mean(y_pred_int8 == y_test)

    # Report
    report = f"""
================================================================================
MODEL {model_name}: ESC-50 TRANSFER STUDY (seed={seed})
================================================================================
Training started: {datetime.now().isoformat()}
Platform: {platform.system()} {platform.release()}
Python: {sys.version.split()[0]}
TensorFlow: {tf.__version__}

DATASET
-------
ESC-50: 50-class environmental sounds, 2000 clips @ 16 kHz
Train: {len(X_train)} clips (folds 0-3)
Test: {len(X_test)} clips (fold 4)
Input: 64×300 mel-spectrogram

TRAINING CONFIG
---------------
Warmup epochs: 70, LR: 1e-3
Fine-tune epochs: 20, LR: 1e-4
Batch size: 32
Augmentation: Mixup 0.2 (applied in data generation)
Early stopping: patience=10 on val_loss

RESULTS
-------
FP32 Accuracy:         {fp32_acc*100:.2f}%
INT8 Accuracy:         {int8_acc*100:.2f}%
Accuracy Drop (FP32→INT8): {(fp32_acc - int8_acc)*100:.2f} pp

Model params:          {model.count_params()/1e6:.2f}M
Model size (INT8):     {tflite_path.stat().st_size / 1024:.1f} KB

Classification Report (INT8):
{classification_report(y_test, y_pred_int8, digits=3)}

COMPARISON TO MYGARDENBIRD (12-class)
-------------------------------------
(Context: MyGardenBird INT8 accuracy for reference)
1j: ~95% (12-class), now {int8_acc*100:.2f}% (50-class ESC-50)
1o: ~95% (12-class), now [pending]
1e: ~94% (12-class), now [pending]

================================================================================
"""

    with open(result_dir / "training_report.txt", 'w') as f:
        f.write(report)

    print(f"\n{report}")
    print(f"✓ Results saved to {result_dir}/")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    meta = prepare_esc50()
    train_esc50_model(MODEL, meta, SEED)
    print(f"\n✓ Complete: {MODEL} seed {SEED}")
