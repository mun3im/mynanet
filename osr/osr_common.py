"""
Shared feature extraction, model loading and OOD scoring for the MynaNet
open-set / OOD study (experiments E1-E4).

CRITICAL: the mel front-end here is copied verbatim from
develop/1o_fcn_epilogue.py (compute_global_stats / compute_spec). Any drift
between the two invalidates every OOD score, because the model would be fed
features it was never trained on. If 1o's front-end changes, change it here
too. The constants are re-declared rather than imported because the training
script executes argparse and TF setup at import time.

Usage: imported by e1_osr_posthoc.py, e2_quant_osr.py, e3_threshold_ops.py
and e4_cascade.py. Not intended to be run directly.
"""

import json
import os

import numpy as np


def get_class_order(run_dir):
    """Return the trained model's true class-name-to-index order.

    CRITICAL: the training script (1o_fcn_epilogue.py, load_data_from_csv())
    assigns class indices by first-appearance order while iterating the
    splits CSV in ['test', 'val', 'train'] order, sorted by *filename* --
    NOT alphabetically by species name. `sorted(set(some_label_list))`
    silently gives a different (wrong) permutation of the same 12 names.
    Found 2026-08-14 when this mismatch produced 0.14% closed-set accuracy
    on a model independently verified at 94.72% during retraining -- a
    near-total derangement, not a training or inference bug.

    training_report.txt's "Class Distribution:" section is written from
    the training script's own `class_labels` dict explicitly sorted by
    index (see that script's `sorted(class_labels.items(), key=lambda x: x[1])`),
    so parsing it recovers the ground truth. Confirmed to match the row
    order sklearn's classification_report prints from the same class_names
    list (`target_names=class_names`), which is a second, independent
    reflection of the same order.
    """
    path = os.path.join(run_dir, "training_report.txt")
    with open(path) as fh:
        lines = fh.readlines()

    start = None
    for i, line in enumerate(lines):
        if line.strip() == "Class Distribution:":
            start = i + 1
            break
    if start is None:
        raise RuntimeError(f"No 'Class Distribution:' section found in {path}")

    order = []
    for line in lines[start:]:
        if not line.strip():
            break
        name = line.split(":")[0].strip()
        order.append(name)
    if not order:
        raise RuntimeError(f"'Class Distribution:' section in {path} was empty")
    return order

TARGET_SR = 16000
AUDIO_LENGTH_SEC = 3
FIXED_AUDIO_LENGTH = TARGET_SR * AUDIO_LENGTH_SEC
HOP_LENGTH = 160
N_FFT = 512
WIN_LENGTH = 400
FMAX = 8000
TIME_FRAMES = 300
PERCENTILE_LOW = 2
PERCENTILE_HIGH = 98
GLOBAL_STATS_SAMPLES = 100

# The 12 core species, in the sorted-directory order Keras/1o assigns label
# indices from. Do not reorder: index i here == logit column i.
CORE_12 = [
    "Asian Koel",
    "Collared Kingfisher",
    "Common Iora",
    "Common Tailorbird",
    "Coppersmith Barbet",
    "Large-tailed Nightjar",
    "Olive-backed Sunbird",
    "Pied Fantail",
    "Spotted Dove",
    "White-breasted Waterhen",
    "White-throated Kingfisher",
    "Yellow-vented Bulbul",
]


# ----------------------------------------------------------------------
# FEATURE EXTRACTION (verbatim from 1o_fcn_epilogue.py)
# ----------------------------------------------------------------------
def compute_spec(audio, sr, gmin, gmax, n_mels=64):
    """Compute and normalise a mel spectrogram. Mirrors 1o exactly."""
    import librosa

    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT,
        win_length=WIN_LENGTH, hop_length=HOP_LENGTH,
        n_mels=n_mels, fmax=FMAX, center=True,
        power=2.0, window='hann'
    )

    if mel.shape[1] > TIME_FRAMES:
        mel = mel[:, :TIME_FRAMES]
    if mel.shape[1] < TIME_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, TIME_FRAMES - mel.shape[1])))

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = np.clip(mel_db, gmin, gmax)
    mel_norm = (mel_db - gmin) / (gmax - gmin + 1e-8)
    return mel_norm[..., np.newaxis].astype(np.float32)


def load_audio(path):
    """Load one clip, fixed to exactly 3 s at 16 kHz."""
    import librosa

    audio, _ = librosa.load(path, sr=TARGET_SR)
    if len(audio) > FIXED_AUDIO_LENGTH:
        audio = audio[:FIXED_AUDIO_LENGTH]
    else:
        audio = np.pad(audio, (0, FIXED_AUDIO_LENGTH - len(audio)))
    return audio


def compute_global_stats(data_dir, n_mels=64, allowed_files=None):
    """Recompute (gmin, gmax) the way 1o does, from the TRAIN split only."""
    import librosa
    from tqdm import tqdm

    all_mel = []
    for class_name in sorted(os.listdir(data_dir)):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir) or class_name.startswith('.'):
            continue
        wavs = [f for f in os.listdir(class_dir) if f.endswith('.wav')]
        if allowed_files is not None:
            wavs = [f for f in wavs if f in allowed_files]
        for f in tqdm(wavs[:GLOBAL_STATS_SAMPLES], desc=class_name, leave=False):
            try:
                audio = load_audio(os.path.join(class_dir, f))
                mel = librosa.feature.melspectrogram(
                    y=audio, sr=TARGET_SR, n_fft=N_FFT,
                    win_length=WIN_LENGTH, hop_length=HOP_LENGTH,
                    n_mels=n_mels, fmax=FMAX, center=True,
                    power=2.0, window='hann'
                )
                all_mel.append(librosa.power_to_db(mel, ref=np.max).flatten())
            except Exception as exc:
                print(f"  warn: {f}: {exc}")
    if not all_mel:
        raise RuntimeError(f"No audio found under {data_dir}")
    cat = np.concatenate(all_mel)
    return (float(np.percentile(cat, PERCENTILE_LOW)),
            float(np.percentile(cat, PERCENTILE_HIGH)))


def stats_cache_path(run_dir):
    return os.path.join(run_dir, "osr_global_stats.json")


def get_global_stats(run_dir, flat_dir, splits_csv, n_mels=64):
    """Load cached (gmin, gmax), else compute from train split and cache.

    Normalisation stats MUST come from the training split only -- deriving
    them from data that includes the OOD clips would leak the OOD
    distribution into the features and inflate rejection performance.
    """
    cache = stats_cache_path(run_dir)
    if os.path.exists(cache):
        with open(cache) as fh:
            d = json.load(fh)
        return d["gmin"], d["gmax"]

    train_files = set()
    with open(splits_csv) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('file_id'):
                continue
            parts = line.split(',')
            if len(parts) >= 2 and parts[1].strip() == 'train':
                train_files.add(parts[0].strip() + '.wav')

    print(f"Computing global stats from {len(train_files)} train files...")
    gmin, gmax = compute_global_stats(flat_dir, n_mels, allowed_files=train_files)
    os.makedirs(run_dir, exist_ok=True)
    with open(cache, 'w') as fh:
        json.dump({"gmin": gmin, "gmax": gmax, "n_train_files": len(train_files)}, fh, indent=2)
    print(f"  gmin={gmin:.2f} gmax={gmax:.2f}  (cached to {cache})")
    return gmin, gmax


def featurise_dir(root, gmin, gmax, n_mels=64, allowed_files=None, limit_per_class=None):
    """Featurise class-subdir layout. Returns (X, labels, paths)."""
    from tqdm import tqdm

    X, labels, paths = [], [], []
    for class_name in sorted(os.listdir(root)):
        cdir = os.path.join(root, class_name)
        if not os.path.isdir(cdir) or class_name.startswith('.'):
            continue
        wavs = sorted(f for f in os.listdir(cdir) if f.endswith('.wav'))
        if allowed_files is not None:
            wavs = [f for f in wavs if f in allowed_files]
        if limit_per_class:
            wavs = wavs[:limit_per_class]
        for f in tqdm(wavs, desc=class_name, leave=False):
            try:
                audio = load_audio(os.path.join(cdir, f))
                X.append(compute_spec(audio, TARGET_SR, gmin, gmax, n_mels))
                labels.append(class_name)
                paths.append(os.path.join(cdir, f))
            except Exception as exc:
                print(f"  warn: {f}: {exc}")
    if not X:
        raise RuntimeError(f"No clips featurised under {root}")
    return np.stack(X), labels, paths


# ----------------------------------------------------------------------
# 1q (16-mel front end) FEATURE EXTRACTION -- ported verbatim from
# develop/1q_mynanet16x184.py's own compute_spec(), NOT from 1o's front end
# above. Added 2026-08-27 to extend the OSR/OOD study to the 1q-16mel
# flagship deployment variant.
#
# Real, load-bearing differences from 1o's compute_spec() (do not merge
# the two paths -- see that function's own docstring for the full
# rationale of each):
#   - n_fft=1024, hop_length=256, win_length=n_fft (16-mel path),
#     fmin=100.0 (not 0) -- DrongoNet-Micro's actual shared filterbank,
#     not 1o's independent front end.
#   - center=False (not True) -- matches TailorNet's own frame arithmetic
#     exactly (184 frames from 48,000 samples with no reflect-padding);
#     using center=True here would silently compute the wrong windowing,
#     not just a different frame count.
#   - Output is TIME-MAJOR (time, mel, 1), not (mel, time, 1).
#   - Normalisation is PER-CLIP min-max over the dB spectrogram, not a
#     fixed global (gmin, gmax) fit on the train split -- 1q has no
#     equivalent of 1o's get_global_stats() at all. Passing gmin/gmax
#     here would be a silent train/inference skew, not a no-op.
# ----------------------------------------------------------------------
N_FFT_1Q = 1024
HOP_LENGTH_1Q = 256
FMIN_1Q = 100.0
FMAX_1Q = 8000
TIME_FRAMES_1Q = 184


def compute_spec_1q(audio, sr, n_mels=16):
    """Mirrors 1q_mynanet16x184.py's compute_spec() exactly (16-mel path:
    win_length == n_fft). Per-clip normalised -- no gmin/gmax needed."""
    import librosa

    win_length = N_FFT_1Q if n_mels == 16 else 400

    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT_1Q,
        win_length=win_length, hop_length=HOP_LENGTH_1Q,
        n_mels=n_mels, fmin=FMIN_1Q, fmax=FMAX_1Q, center=False,
        power=2.0, window='hann'
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = mel_db.T  # (freq, time) -> (time, freq)

    if mel_db.shape[0] > TIME_FRAMES_1Q:
        mel_db = mel_db[:TIME_FRAMES_1Q, :]
    elif mel_db.shape[0] < TIME_FRAMES_1Q:
        pad = ((0, TIME_FRAMES_1Q - mel_db.shape[0]), (0, 0))
        mel_db = np.pad(mel_db, pad, mode='constant',
                         constant_values=mel_db.min())

    mel_min, mel_max = mel_db.min(), mel_db.max()
    if mel_max - mel_min > 1e-6:
        mel_norm = (mel_db - mel_min) / (mel_max - mel_min)
    else:
        mel_norm = np.zeros_like(mel_db)

    return mel_norm[..., np.newaxis].astype(np.float32)  # (TIME_FRAMES, n_mels, 1)


def featurise_dir_1q(root, n_mels=16, allowed_files=None, limit_per_class=None):
    """1q counterpart of featurise_dir() -- no gmin/gmax (per-clip norm)."""
    from tqdm import tqdm

    X, labels, paths = [], [], []
    for class_name in sorted(os.listdir(root)):
        cdir = os.path.join(root, class_name)
        if not os.path.isdir(cdir) or class_name.startswith('.'):
            continue
        wavs = sorted(f for f in os.listdir(cdir) if f.endswith('.wav'))
        if allowed_files is not None:
            wavs = [f for f in wavs if f in allowed_files]
        if limit_per_class:
            wavs = wavs[:limit_per_class]
        for f in tqdm(wavs, desc=class_name, leave=False):
            try:
                audio = load_audio(os.path.join(cdir, f))
                X.append(compute_spec_1q(audio, TARGET_SR, n_mels))
                labels.append(class_name)
                paths.append(os.path.join(cdir, f))
            except Exception as exc:
                print(f"  warn: {f}: {exc}")
    if not X:
        raise RuntimeError(f"No clips featurised under {root}")
    return np.stack(X), labels, paths


def featurise_flat_1q(root, n_mels=16, limit=None):
    """1q counterpart of featurise_flat() -- no gmin/gmax (per-clip norm)."""
    from tqdm import tqdm

    wavs = sorted(f for f in os.listdir(root) if f.endswith('.wav'))
    if limit:
        wavs = wavs[:limit]
    X, paths = [], []
    for f in tqdm(wavs, desc=os.path.basename(root), leave=False):
        try:
            audio = load_audio(os.path.join(root, f))
            X.append(compute_spec_1q(audio, TARGET_SR, n_mels))
            paths.append(os.path.join(root, f))
        except Exception as exc:
            print(f"  warn: {f}: {exc}")
    if not X:
        raise RuntimeError(f"No clips featurised under {root}")
    return np.stack(X), paths


def featurise_flat(root, gmin, gmax, n_mels=64, limit=None):
    """Featurise a directory of loose .wav files (e.g. SEABAD negatives)."""
    from tqdm import tqdm

    wavs = sorted(f for f in os.listdir(root) if f.endswith('.wav'))
    if limit:
        wavs = wavs[:limit]
    X, paths = [], []
    for f in tqdm(wavs, desc=os.path.basename(root), leave=False):
        try:
            audio = load_audio(os.path.join(root, f))
            X.append(compute_spec(audio, TARGET_SR, gmin, gmax, n_mels))
            paths.append(os.path.join(root, f))
        except Exception as exc:
            print(f"  warn: {f}: {exc}")
    if not X:
        raise RuntimeError(f"No clips featurised under {root}")
    return np.stack(X), paths


# ----------------------------------------------------------------------
# MODEL INFERENCE
# ----------------------------------------------------------------------
def fp32_logits_and_embeddings(keras_path, X, batch_size=64):
    """Return (logits, penultimate embeddings) from the FP32 .keras model.

    1o ends in Dense(n_classes, softmax). We rebuild a logit view by taking
    the final Dense layer's pre-activation, and take its input as the
    embedding used for the Mahalanobis score.
    """
    # Must be tf_keras (legacy Keras 2), imported the same way the training
    # script imports it (`import tf_keras as keras`) -- NOT `tensorflow.keras`.
    # In this environment `tf.keras.*` resolves through the separately
    # installed standalone `keras` package (Keras 3), a different codebase
    # from tf_keras despite near-identical APIs and error text. 1o was saved
    # by tf_keras and going back through tf_keras is also what actually
    # propagates safe_mode=False into nested Functional-model layer
    # reconstruction -- going through tf.keras's bridge raised the identical
    # "Lambda layer... disallowed by default" error even with safe_mode=False
    # passed, because Keras 3's loader silently drops it partway through
    # in this version. Confirmed by testing both loaders directly against
    # the same file 2026-08-14 before settling on this one. Mixing packages
    # matters beyond the loader too: a model loaded via tf_keras contains
    # tf_keras.layers.Dense instances, which `isinstance(x, tf.keras.layers.Dense)`
    # would silently fail to match (different class, different package) --
    # so the isinstance check and the embedding sub-model below must also use
    # tf_keras, not tensorflow.keras, or this looks like it works but never
    # finds the Dense layer.
    import tf_keras as keras

    # safe_mode=False: 1o's architecture includes a Lambda layer with a real
    # Python lambda inside (not just a name reference), which safe-mode
    # deserialization blocks against arbitrary-code-execution risk from
    # untrusted models. keras_path here is always one of our own
    # run_osr_retrain.sh outputs -- same trusted training pipeline that just
    # reproduced the published 94.56% 5-seed accuracy -- so this is a
    # deliberate, scoped opt-out, not a blanket relaxation.
    model = keras.models.load_model(keras_path, compile=False, safe_mode=False)

    dense = None
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Dense):
            dense = layer
            break
    if dense is None:
        raise RuntimeError(f"No Dense output layer found in {keras_path}")

    embed_model = keras.Model(model.inputs, dense.input)
    embeddings = embed_model.predict(X, batch_size=batch_size, verbose=0)

    W, b = dense.get_weights()
    logits = embeddings @ W + b
    return logits.astype(np.float64), embeddings.astype(np.float64)


def int8_logits(tflite_path, X):
    """Run the INT8 .tflite and return dequantised output scores.

    The 1o converter sets inference_output_type=int8 AFTER a softmax, so the
    dequantised output is a probability vector, not logits. E2 compares OOD
    scoring on this quantised probability vector against the FP32 path -- that
    asymmetry is exactly the effect under study, so we surface the raw
    dequantised values and let callers decide.
    """
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    in_scale, in_zp = inp['quantization']
    out_scale, out_zp = out['quantization']

    scores = []
    for i in range(len(X)):
        x = X[i:i + 1]
        if inp['dtype'] == np.int8:
            xq = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
        else:
            xq = x.astype(inp['dtype'])
        interp.set_tensor(inp['index'], xq)
        interp.invoke()
        y = interp.get_tensor(out['index'])[0]
        if out['dtype'] == np.int8:
            y = (y.astype(np.float64) - out_zp) * out_scale
        scores.append(y.astype(np.float64))
    return np.stack(scores)


# ----------------------------------------------------------------------
# OOD SCORING RULES  (higher score == more confidently IN-distribution)
# ----------------------------------------------------------------------
def _softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def score_msp(logits, T=1.0):
    """Maximum softmax probability (Hendrycks & Gimpel baseline)."""
    return _softmax(logits, T).max(axis=1)


def score_max_logit(logits):
    return logits.max(axis=1)


def score_energy(logits, T=1.0):
    """Negative free energy (Liu et al. 2020). Higher == in-distribution."""
    z = logits / T
    m = z.max(axis=1, keepdims=True)
    return (T * (m[:, 0] + np.log(np.exp(z - m).sum(axis=1))))


def score_entropy(logits, T=1.0):
    p = _softmax(logits, T)
    return -(-(p * np.log(p + 1e-12)).sum(axis=1))


def fit_mahalanobis(embeddings, labels_idx, n_classes):
    """Class-conditional Gaussians with a shared covariance, fit on ID train."""
    d = embeddings.shape[1]
    means = np.zeros((n_classes, d))
    centred = []
    for c in range(n_classes):
        m = embeddings[labels_idx == c]
        if len(m) == 0:
            continue
        means[c] = m.mean(axis=0)
        centred.append(m - means[c])
    centred = np.concatenate(centred, axis=0)
    cov = np.cov(centred, rowvar=False)
    cov += np.eye(d) * 1e-6
    return means, np.linalg.pinv(cov)


def score_mahalanobis(embeddings, means, prec):
    """Negative min class-conditional Mahalanobis distance."""
    out = np.empty((len(embeddings), len(means)))
    for c, mu in enumerate(means):
        delta = embeddings - mu
        out[:, c] = np.einsum('ij,jk,ik->i', delta, prec, delta)
    return -out.min(axis=1)


SCORE_FNS = {
    "msp": lambda lg, **kw: score_msp(lg),
    "msp_T2": lambda lg, **kw: score_msp(lg, T=2.0),
    "max_logit": lambda lg, **kw: score_max_logit(lg),
    "energy": lambda lg, **kw: score_energy(lg, T=1.0),
    "entropy": lambda lg, **kw: score_entropy(lg),
}


# ----------------------------------------------------------------------
# METRICS
# ----------------------------------------------------------------------
def auroc(id_scores, ood_scores):
    """AUROC via rank statistic; ID treated as the positive class."""
    from scipy.stats import rankdata

    y = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    s = np.concatenate([id_scores, ood_scores])
    r = rankdata(s)
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def aupr_in(id_scores, ood_scores):
    from sklearn.metrics import average_precision_score

    y = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    return average_precision_score(y, np.concatenate([id_scores, ood_scores]))


def fpr_at_tpr(id_scores, ood_scores, tpr=0.95):
    """Fraction of OOD accepted at a threshold retaining `tpr` of ID."""
    thr = np.percentile(id_scores, 100 * (1 - tpr))
    return float((ood_scores >= thr).mean())


def bootstrap_auroc_ci(id_scores, ood_scores, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        a = rng.choice(id_scores, len(id_scores), replace=True)
        b = rng.choice(ood_scores, len(ood_scores), replace=True)
        vals[i] = auroc(a, b)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_scores(id_scores, ood_scores, n_boot=2000):
    lo, hi = bootstrap_auroc_ci(id_scores, ood_scores, n_boot=n_boot)
    return {
        "auroc": float(auroc(id_scores, ood_scores)),
        "auroc_ci_lo": lo,
        "auroc_ci_hi": hi,
        "aupr_in": float(aupr_in(id_scores, ood_scores)),
        "fpr_at_95tpr": fpr_at_tpr(id_scores, ood_scores, 0.95),
        "n_id": int(len(id_scores)),
        "n_ood": int(len(ood_scores)),
    }
