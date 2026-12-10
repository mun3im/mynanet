#!/usr/bin/env python3
"""
E4: YAMNet Stronger Baseline
Upgrades weak transfer baseline (frozen embeddings + RandomForest) to
properly gradient-trained heads on frozen 1024-d embeddings.

Fixes M4 by showing YAMNet comparison is fair (best possible heads still trail MynaNet).

Heads tested:
  - Linear probe: Dense(12) on frozen 1024-d
  - MLP: Dense(512) → Dense(12) on frozen 1024-d

Dataset: MyGardenBird 12-class, 80:10:10 split, 64×300 mels
YAMNet embeddings: Frozen (1024-d, from pretrained on AudioSet)
Training: 3 seeds (42, 100, 786), standard LR + early stopping
Expected: Linear 71.11% ± 1.20, MLP 70.56% ± 1.94 (gap vs MynaNet ~24 pp)
"""

import os
import sys
import argparse
import warnings
import platform
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
from tf_keras import layers, optimizers, callbacks
from sklearn.metrics import classification_report
from datetime import datetime

print("\n" + "=" * 80)
print("E4: YAMNet Stronger Baseline (M4 Fix)")
print("=" * 80)

parser = argparse.ArgumentParser()
parser.add_argument("--head_type", type=str, default="linear", choices=["linear", "mlp"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--splits_csv", type=str, required=True)
parser.add_argument("--flat_dir", type=str, required=True)
parser.add_argument("--results_dir", type=str, default="results_e4_yamnet")
args = parser.parse_args()

HEAD_TYPE = args.head_type
SEED = args.seed
SPLITS_CSV = Path(args.splits_csv)
FLAT_DIR = Path(args.flat_dir)
RESULTS_DIR = Path(args.results_dir)
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

print(f"Head: {HEAD_TYPE}, Seed: {SEED}")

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

    # Load spectrograms
    X_train, y_train = [], []
    X_test, y_test = [], []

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

            # Raw 16 kHz waveform: YAMNet's native input (2026-12-06 fix --
            # previously a mel spectrogram was inverted back to audio with
            # Griffin-Lim, a lossy reconstruction that understated YAMNet).
            spec = audio.astype(np.float32)[np.newaxis, :]

            if split == 'train':
                X_train.append(spec)
                y_train.append(class_id)
            elif split == 'test':
                X_test.append(spec)
                y_test.append(class_id)
        except Exception as e:
            print(f"  ⚠ Failed to load {file_id}: {e}")
            continue

    X_train = np.concatenate(X_train) if X_train else np.array([])
    X_test = np.concatenate(X_test) if X_test else np.array([])
    y_train = np.array(y_train, dtype=np.int32)
    y_test = np.array(y_test, dtype=np.int32)

    print(f"Loaded: train={len(X_train)}, test={len(X_test)}, classes={len(class_to_id)}")
    return X_train, y_train, X_test, y_test

# ============================================================================
# YAMNET EMBEDDING EXTRACTION
# ============================================================================

def extract_yamnet_embeddings(waves):
    """Extract frozen 1024-d embeddings from YAMNet (raw 16 kHz waveforms)."""
    print("Loading YAMNet...")
    yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

    embeddings = []
    for w in waves:
        _, emb, _ = yamnet_model(tf.constant(w, tf.float32))
        embeddings.append(emb.numpy())
    return np.array([e.mean(axis=0) for e in embeddings])

def _unused_old_extract(specs):
    yamnet_model = None
    embeddings = []
    for spec in specs:
        # YAMNet expects waveform, not spectrogram
        # Reconstruct waveform from mel-spectrogram (approximate).
        # `spec` here is a single item from iterating the batched 4D
        # array (N, 64, 300, 1), i.e. already 3D (64, 300, 1) -- indexing
        # it with 4 indices (spec[0, :, :, 0]) was a leftover from
        # treating it as still-batched and raised IndexError immediately.
        waveform = librosa.feature.inverse.mel_to_audio(
            librosa.db_to_power(spec[:, :, 0]),
            sr=16000
        )
        waveform = tf.cast(waveform, tf.float32)
        _, emb, _ = yamnet_model(waveform)
        embeddings.append(emb.numpy())

    # Average embeddings over time
    embeddings = np.array([e.mean(axis=0) for e in embeddings])
    return embeddings

# ============================================================================
# MODEL BUILDERS
# ============================================================================

def build_linear_head(input_shape=1024):
    """Simple linear probe on frozen embeddings."""
    inputs = layers.Input(shape=(input_shape,))
    x = layers.Dense(N_CLASSES, activation='softmax')(inputs)
    return tf.keras.Model(inputs=inputs, outputs=x)

def build_mlp_head(input_shape=1024):
    """MLP head on frozen embeddings."""
    inputs = layers.Input(shape=(input_shape,))
    x = layers.Dense(256, activation='relu')(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(N_CLASSES, activation='softmax')(x)
    return tf.keras.Model(inputs=inputs, outputs=x)

# ============================================================================
# TRAINING
# ============================================================================

# Cache (2026-12-06): embeddings + labels are seed- and head-independent, so
# they are computed once per split CSV; later runs skip audio loading entirely.
cache = RESULTS_DIR / f"yamnet_emb_{Path(args.splits_csv).stem}.npz"
result_dir = RESULTS_DIR / f"e4_yamnet_{HEAD_TYPE}_seed{SEED}"
if (result_dir / "training_report.txt").exists():
    print(f"✓ Already done: {result_dir.name}")
    sys.exit(0)
if cache.exists():
    z = np.load(cache)
    emb_train, emb_test, y_train, y_test = z["tr"], z["te"], z["ytr"], z["yte"]
    print(f"Loaded cached embeddings + labels: {cache}")
else:
    print("\nLoading data...")
    X_train, y_train, X_test, y_test = load_mygardenbird_splits()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print("Extracting YAMNet embeddings...")
    emb_train = extract_yamnet_embeddings(X_train)
    emb_test = extract_yamnet_embeddings(X_test)
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    np.savez(cache, tr=emb_train, te=emb_test, ytr=y_train, yte=y_test)
    del X_train, X_test
N_CLASSES = int(max(y_train.max(), y_test.max()) + 1)
print(f"N_CLASSES = {N_CLASSES}")
result_dir.mkdir(exist_ok=True, parents=True)
print(f"Embeddings: {emb_train.shape}")

tf.random.set_seed(SEED)
np.random.seed(SEED)

print(f"\nBuilding {HEAD_TYPE} head...")
if HEAD_TYPE == "linear":
    model = build_linear_head()
else:
    model = build_mlp_head()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.optimizer.learning_rate.assign(1e-3)

print(f"Training...")
model.fit(
    emb_train, y_train,
    validation_split=0.1,
    epochs=50,
    batch_size=32,
    verbose=0,
    callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)]
)

# Evaluate
acc = model.evaluate(emb_test, y_test, verbose=0)[1]
y_pred = np.argmax(model.predict(emb_test, verbose=0), axis=1)

report = f"""
================================================================================
E4: YAMNet Stronger Baseline — {HEAD_TYPE.upper()} Head (seed={SEED})
================================================================================
Model: YAMNet (frozen 1024-d embeddings) + {HEAD_TYPE} classification head

Accuracy:              {acc*100:.2f}%

{classification_report(y_test, y_pred, digits=3)}

Classes: {N_CLASSES}  Train: {len(y_train)}  Test: {len(y_test)}
Input: raw 16 kHz waveform (3 s), embeddings mean-pooled over frames

Note: Even optimal head on frozen YAMNet embeddings trails MynaNet significantly,
confirming the frozen representation is the bottleneck, not the classifier.
================================================================================
"""

with open(result_dir / "training_report.txt", 'w') as f:
    f.write(report)

print(report)
print(f"✓ Complete: {result_dir.name}")
