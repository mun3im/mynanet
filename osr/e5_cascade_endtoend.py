#!/usr/bin/env python3
"""
E5 -- End-to-end measured cascade: DrongoNet-Micro gate -> MynaNet 1o classifier.

WHY THIS EXISTS (vs E4)
-----------------------
E4 composes the cascade *analytically*: it takes DrongoNet-Micro's recall and
false-positive rate as measured on SEABAD and multiplies them through. That is
fine for latency/flash, but it answers the accuracy question only under the
assumption that the gate behaves on MyGardenBird audio the way it behaves on
SEABAD audio. That assumption is untested and is exactly what a reviewer would
challenge: SEABAD negatives are largely temperate environmental corpora, while
the clips MynaNet actually sees in deployment are tropical Xeno-canto birds.

E5 removes the assumption. It runs BOTH INT8 models over the SAME audio, clip by
clip, and reports the composed system's behaviour directly.

WHAT IT MEASURES
----------------
Three evaluation sets, all 3 s / 16 kHz mono:

  KNOWN    MyGardenBird test split (the 12 trained species)
  OOD-1    SEABAD negatives            -- non-bird environmental audio
  OOD-2    MyGardenBird-Plus           -- unknown BIRD species (Common Myna,
                                         Zebra Dove); the tier the gate cannot
                                         help with, by construction

and three configurations:

  (a) MynaNet alone      every window classified; no rejection at all
  (b) Cascade            DrongoNet gate at tau -> MynaNet on survivors
  (c) [reference]        threshold-only numbers come from E1/E4, not recomputed

The headline quantities are the end-to-end closed-set accuracy on KNOWN (which
the gate can only *reduce*, never improve) and the false-species rate on OOD-1
and OOD-2 (which the gate should reduce on OOD-1 and should NOT reduce on OOD-2).

FRONT-END DISCIPLINE
--------------------
The two models use DIFFERENT mel front-ends and both must match their own
training exactly or every number here is meaningless:

  MynaNet   64 x 300, n_fft=512, win=400, hop=160, center=True, GLOBAL min-max
            -> imported from osr_common so it cannot drift
  DrongoNet 184 x 16, n_fft=1024, hop=256, fmin=100, fmax=8000, center=False,
            PER-SAMPLE min-max
            -> copied verbatim from drongonet/develop/6b_micro_final.py
               compute_mel_spectrogram(); do not "tidy" it

Class index order for MynaNet is recovered via osr_common.get_class_order(),
which parses training_report.txt -- NOT sorted(set(labels)), which silently
yields a wrong permutation (see that function's docstring).

CPU ONLY. Set CUDA_VISIBLE_DEVICES="" before running; the GPU is reserved for
MynaNet training.

Example:
  CUDA_VISIBLE_DEVICES="" python3 e5_cascade_endtoend.py \
      --run_dir  .../1o_..._rand42_..._linux \
      --flat_dir /Volumes/Evo/MYGARDENBIRD/mygardenbird16khz \
      --splits_csv /Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv \
      --gate_model ~/Dropbox/Conda/drongonet/deploy/drongonet_micro_int8.tflite \
      --ood_nonbird_dir /Volumes/Evo/seabad/negative \
      --ood_species_dir /Volumes/Evo/MYGARDENBIRD/mygardenbirdplus16khz
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osr_common as oc  # noqa: E402

AUDIO_EXT = (".wav", ".flac", ".ogg", ".mp3")

# --- DrongoNet-Micro front-end constants (verbatim, 6b_micro_final.py) -------
G_SR = 16000
G_N_MELS = 16
G_N_FFT = 1024
G_HOP = 256
G_FMIN = 100.0
G_FMAX = 8000.0
G_FRAMES = 184


def gate_spec(waveform):
    """DrongoNet-Micro mel. Copied verbatim from 6b_micro_final.py."""
    import librosa

    mel = librosa.feature.melspectrogram(
        y=waveform, sr=G_SR, n_fft=G_N_FFT, hop_length=G_HOP,
        n_mels=G_N_MELS, fmin=G_FMIN, fmax=G_FMAX, center=False,
    )
    db = librosa.power_to_db(mel, ref=np.max).T          # (time, mels)
    if db.shape[0] > G_FRAMES:
        db = db[:G_FRAMES, :]
    elif db.shape[0] < G_FRAMES:
        db = np.pad(db, ((0, G_FRAMES - db.shape[0]), (0, 0)),
                    mode="constant", constant_values=db.min())
    lo, hi = db.min(), db.max()
    db = (db - lo) / (hi - lo) if (hi - lo) > 1e-6 else np.zeros_like(db)
    return db[..., np.newaxis].astype(np.float32)        # (184, 16, 1)


# --- TFLite helpers ---------------------------------------------------------
def make_interp(path):
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    return it


def tflite_batch(interp, X, batch_log=None):
    """Run an INT8/float TFLite model over X (N,...), honouring quantisation."""
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    res = []
    for i in range(X.shape[0]):
        x = X[i:i + 1]
        if in_scale not in (0, None):
            x = np.round(x / in_scale + in_zp).astype(inp["dtype"])
        else:
            x = x.astype(inp["dtype"])
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"])[0].astype(np.float32)
        if out_scale not in (0, None):
            y = (y - out_zp) * out_scale
        res.append(y)
        if batch_log and (i + 1) % batch_log == 0:
            print(f"      .. {i + 1}/{X.shape[0]}", flush=True)
    return np.stack(res)


# --- data listing -----------------------------------------------------------
def list_test_clips(flat_dir, splits_csv):
    """(path, species) for the test split. Mirrors the training loader's dirs."""
    want = set()
    with open(splits_csv) as fh:
        for row in csv.DictReader(l for l in fh if not l.startswith("#")):
            if row.get("split", "").strip() == "test":
                want.add(row["file_id"].strip())
    items = []
    for species in sorted(os.listdir(flat_dir)):
        sdir = os.path.join(flat_dir, species)
        if not os.path.isdir(sdir):
            continue
        for fn in sorted(os.listdir(sdir)):
            if not fn.lower().endswith(AUDIO_EXT):
                continue
            if os.path.splitext(fn)[0] in want:
                items.append((os.path.join(sdir, fn), species))
    return items


def list_flat(root, limit=None):
    out = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if fn.lower().endswith(AUDIO_EXT):
                out.append(os.path.join(dirpath, fn))
    out.sort()
    if limit:
        rng = np.random.RandomState(0)
        if len(out) > limit:
            out = [out[i] for i in sorted(rng.choice(len(out), limit, replace=False))]
    return out


def featurise_pair(paths, gmin, gmax):
    """Load each clip ONCE, return (gate_specs, myna_specs)."""
    G, M = [], []
    for i, p in enumerate(paths):
        try:
            a = oc.load_audio(p)
        except Exception:
            continue
        G.append(gate_spec(a))
        M.append(oc.compute_spec(a, oc.TARGET_SR, gmin, gmax, 64))
        if (i + 1) % 250 == 0:
            print(f"    featurised {i + 1}/{len(paths)}", flush=True)
    if not G:
        return None, None
    return np.stack(G), np.stack(M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--flat_dir", required=True)
    ap.add_argument("--splits_csv", required=True)
    ap.add_argument("--gate_model", required=True)
    ap.add_argument("--tau", type=float, default=0.35,
                    help="DrongoNet-Micro operating threshold (deployed: 0.35)")
    ap.add_argument("--gate_bird_index", type=int, default=1)
    ap.add_argument("--ood_nonbird_dir", default=None)
    ap.add_argument("--ood_species_dir", default=None)
    ap.add_argument("--limit_nonbird", type=int, default=1200)
    ap.add_argument("--limit_species", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args()

    out_dir = a.out_dir or os.path.join(a.run_dir, "osr")
    os.makedirs(out_dir, exist_ok=True)

    print("[1/5] class order + global mel stats", flush=True)
    class_names = oc.get_class_order(a.run_dir)
    gmin, gmax = oc.get_global_stats(a.run_dir, a.flat_dir, a.splits_csv, 64)
    print(f"      {len(class_names)} classes; gmin={gmin:.3f} gmax={gmax:.3f}", flush=True)

    myna_path = os.path.join(a.run_dir, "model_int8.tflite")
    myna = make_interp(myna_path)
    gate = make_interp(a.gate_model)

    results = {
        "run_dir": a.run_dir, "tau": a.tau,
        "gate_model": a.gate_model, "myna_model": myna_path,
        "class_names": class_names,
    }

    # ---------------- KNOWN ----------------
    print("[2/5] KNOWN: MyGardenBird test split", flush=True)
    items = list_test_clips(a.flat_dir, a.splits_csv)
    print(f"      {len(items)} clips", flush=True)
    paths = [p for p, _ in items]
    labels = np.array([class_names.index(s) for _, s in items])
    Gx, Mx = featurise_pair(paths, gmin, gmax)

    gate_p = tflite_batch(gate, Gx)[:, a.gate_bird_index]
    passed = gate_p >= a.tau
    pred = tflite_batch(myna, Mx).argmax(1)
    correct = pred == labels

    n = len(labels)
    myna_alone_acc = float(correct.mean())
    gate_recall = float(passed.mean())
    cascade_acc = float((passed & correct).mean())     # gated-out clips are losses
    acc_on_passed = float(correct[passed].mean()) if passed.any() else float("nan")

    results["known"] = {
        "n": int(n),
        "mynanet_alone_accuracy": myna_alone_acc,
        "gate_pass_rate_recall": gate_recall,
        "cascade_endtoend_accuracy": cascade_acc,
        "accuracy_on_gate_survivors": acc_on_passed,
        "accuracy_lost_to_gate_pp": (myna_alone_acc - cascade_acc) * 100.0,
    }
    print(f"      MynaNet alone {myna_alone_acc*100:.2f}% | gate pass {gate_recall*100:.2f}%"
          f" | cascade {cascade_acc*100:.2f}%", flush=True)

    # ---------------- OOD ----------------
    for key, root, lim in (("ood1_nonbird", a.ood_nonbird_dir, a.limit_nonbird),
                           ("ood2_unknown_species", a.ood_species_dir, a.limit_species)):
        if not root or not os.path.isdir(root):
            print(f"[--] {key}: skipped (no dir)", flush=True)
            continue
        print(f"[3/5] {key}: {root}", flush=True)
        ps = list_flat(root, lim)
        print(f"      {len(ps)} clips", flush=True)
        Gx, Mx = featurise_pair(ps, gmin, gmax)
        if Gx is None:
            continue
        gp = tflite_batch(gate, Gx)[:, a.gate_bird_index]
        pas = gp >= a.tau
        # every survivor is assigned SOME species -> a false species record
        results[key] = {
            "n": int(Gx.shape[0]),
            "mynanet_alone_false_species_rate": 1.0,
            "cascade_false_species_rate": float(pas.mean()),
            "gate_rejection_rate": float(1.0 - pas.mean()),
            "reduction_factor_vs_mynanet_alone":
                float(1.0 / pas.mean()) if pas.mean() > 0 else float("inf"),
        }
        print(f"      cascade false-species rate {pas.mean()*100:.2f}%"
              f"  (gate rejects {100*(1-pas.mean()):.2f}%)", flush=True)

    print("[5/5] writing", flush=True)
    dest = os.path.join(out_dir, "e5_cascade_endtoend.json")
    with open(dest, "w") as fh:
        json.dump(results, fh, indent=2)
    print("wrote", dest, flush=True)


if __name__ == "__main__":
    main()
