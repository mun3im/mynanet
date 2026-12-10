"""Five-seed INT8 confusion matrix for 1o on fifteen-class MyGardenBird v2.0.

Reuses 1o_fcn_epilogue.py's own preprocessing (compute_global_stats on the
train files, compute_spec, test-first label order) so inputs are identical to
training-time evaluation; each model's recomputed accuracy is asserted against
its training_report.txt. Only the 866 test clips are decoded. Results are
cached (test spectrograms + per-seed predictions) so re-plotting is free.

Usage: CUDA_VISIBLE_DEVICES="" nice -n 19 python3 make_confusion_1o_15sp.py OUT_DIR
"""
import importlib.util
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
FLAT = "/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz"
CSV = ("/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/"
       "splits_mip_80_10_10_sitegrouped.csv")
RES = os.path.expanduser("~/mynanet_results/develop/results_mygardenbird_1_linux")
B = ("1o_mbv3_matchbox_15sp_mels64_64x184_globalnorm_drop05_rand{s}_warm70_"
     "mixup0.2_split80:10:10_linux")
DIRS = {42: B.format(s=42) + "_rerun20261208gpu", 100: B.format(s=100) + "_rerun20261208gpu",
        786: B.format(s=786) + "_rerun20261207", 7: B.format(s=7) + "_rerun20261207",
        2020: B.format(s=2020) + "_rerun20261207"}  # canonical 1o set (all artifacts), 2026-12-07
CACHE = os.path.join(OUT, "confusion_1o_15sp_cache.npz")

spec = importlib.util.spec_from_file_location(
    "m1o", os.path.join(HERE, "..", "develop", "1o_fcn_epilogue.py"))
m = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0]]  # module parses no args at import, but be safe
spec.loader.exec_module(m)
import librosa
import tensorflow as tf

if os.path.exists(CACHE):
    z = np.load(CACHE, allow_pickle=True)
    X, y, names = z["X"], z["y"], list(z["names"])
    print("loaded test-spectrogram cache", CACHE)
else:
    splits = m.parse_splits_csv(CSV)
    train = {f for f, s in splits.items() if s == "train"}
    gmin, gmax = m.compute_global_stats(FLAT, 64, allowed_files=train)
    lookup = {}
    for c in sorted(os.listdir(FLAT)):
        d = os.path.join(FLAT, c)
        if os.path.isdir(d) and not c.startswith("."):
            for f in os.listdir(d):
                if f.endswith(".wav"):
                    lookup[f] = (c, os.path.join(d, f))
    labels, X, y = {}, [], []
    for fn, s in sorted(splits.items()):
        if s != "test" or fn not in lookup:
            continue
        c, p = lookup[fn]
        labels.setdefault(c, len(labels))
        a, _ = librosa.load(p, sr=m.TARGET_SR)
        a = a[:m.FIXED_AUDIO_LENGTH] if len(a) > m.FIXED_AUDIO_LENGTH else \
            np.pad(a, (0, m.FIXED_AUDIO_LENGTH - len(a)))
        X.append(m.compute_spec(a, m.TARGET_SR, gmin, gmax, 64))
        y.append(labels[c])
    X, y, names = np.array(X, np.float32), np.array(y), list(labels)
    np.savez(CACHE, X=X, y=y, names=np.array(names))

# Predictions cached per model directory, so a changed seed set only
# re-infers the new models.
PRED_CACHE = os.path.join(OUT, "confusion_1o_15sp_preds.npz")
pc = dict(np.load(PRED_CACHE)) if os.path.exists(PRED_CACHE) else {}
preds = {}
for s, d in DIRS.items():
    if d not in pc:
        it = tf.lite.Interpreter(model_path=os.path.join(RES, d, "model_int8.tflite"))
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]
        sc, zp = i["quantization"]
        pr = []
        for k in range(len(X)):
            it.set_tensor(i["index"], (X[k:k + 1] / sc + zp).astype(np.int8))
            it.invoke()
            pr.append(int(np.argmax(it.get_tensor(o["index"]))))
        pc[d] = np.array(pr)
        np.savez(PRED_CACHE, **pc)
    preds[s] = pc[d]

for s, d in DIRS.items():
    acc = 100 * np.mean(preds[s] == y)
    rep = open(os.path.join(RES, d, "training_report.txt")).read()
    want = float(re.search(r"INT8: ([\d.]+)%", rep)[1])
    print(f"seed {s}: recomputed {acc:.2f}% vs report {want:.2f}%")
    assert abs(acc - want) < 0.06, "preprocessing mismatch"

# Row-normalised confusion, summed over the five seeds.
n = len(names)
cm = np.zeros((n, n))
for s in DIRS:
    for t, p in zip(y, preds[s]):
        cm[t, p] += 1
cmn = cm / cm.sum(1, keepdims=True)
np.save(os.path.join(OUT, "confusion_1o_15sp_rownorm.npy"), cmn)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "sans-serif"
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for r in range(n):
    for c in range(n):
        v = cmn[r, c]
        if v >= 0.005:
            ax.text(c, r, f"{v * 100:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else "black")
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(names, rotation=55, ha="right", fontsize=9)
ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
ax.set_ylabel("True", fontsize=12, fontweight="bold")
ax.set_title("MynaNet (1o) INT8 confusion, 5 seeds pooled (% of true class)", fontsize=13)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_1o_15sp.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(OUT, "confusion_1o_15sp_preview.png"), dpi=150, bbox_inches="tight")
off = [(cmn[r, c], names[r], names[c]) for r in range(n) for c in range(n) if r != c]
for v, a, b in sorted(off, reverse=True)[:8]:
    print(f"{a} -> {b}: {v * 100:.1f}%")
