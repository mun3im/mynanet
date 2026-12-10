"""Open-set recognition for 1o on fifteen-class MyGardenBird v2.0 (2026-12-07).

Replaces the twelve-class E1/E2 study. Two OOD tiers:
  tier 1  non-bird environmental: first 1,200 (sorted) SEABAD negatives
  tier 2  unknown bird species: the 16 SEA-BIRD30 species NOT among the 15
          trained classes (same Xeno-canto curation pipeline), first 75
          clips (sorted) per species = 1,200 clips
Six post-hoc rules on FP32 (MSP, MSP T=2, max-logit, energy, entropy,
Mahalanobis on the penultimate embedding), plus MSP/entropy on the INT8
model's dequantised softmax for the FP32-vs-INT8 comparison.

Features come from develop/1o_fcn_epilogue.py's OWN compute_global_stats /
compute_spec (64x184, fmin=100, center=False): osr_common.py's front end is
the old 64x300 one and must not be used for these models. Features are
computed once and cached; per-seed work is inference + scoring only.
Each seed's recomputed closed-set FP32/INT8 accuracy is asserted against
its training_report.txt.

Usage: python3 osr_15sp.py OUT_DIR
"""
import csv
import importlib.util
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import osr_common as C  # scoring + metrics only

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
FLAT = "/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz"
CSV = ("/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/"
       "splits_mip_80_10_10_sitegrouped.csv")
NONBIRD = "/Volumes/Evo/seabad/negative"
SB30 = "/Volumes/Evo/SEA-BIRD30/wavs"
RES = os.path.expanduser("~/mynanet_results/develop/results_mygardenbird_1_linux")
B = ("1o_mbv3_matchbox_15sp_mels64_64x184_globalnorm_drop05_rand{s}_warm70_"
     "mixup0.2_split80:10:10_linux")
DIRS = {42: B.format(s=42) + "_rerun20261208gpu", 100: B.format(s=100) + "_rerun20261208gpu",
        786: B.format(s=786) + "_rerun20261207", 7: B.format(s=7) + "_rerun20261207",
        2020: B.format(s=2020) + "_rerun20261207"}  # canonical 1o set (all artifacts), 2026-12-07
FEAT = os.path.join(OUT, "features_cache.npz")

spec = importlib.util.spec_from_file_location(
    "m1o", os.path.join(HERE, "..", "develop", "1o_fcn_epilogue.py"))
m = importlib.util.module_from_spec(spec)
argv = sys.argv
sys.argv = [argv[0]]
spec.loader.exec_module(m)
sys.argv = argv
import librosa


def int8_probs(tflite_path, X):
    """INT8 softmax output, quantising inputs exactly as 1o_fcn_epilogue.py's
    evaluate_tflite does (truncating astype(int8), no rounding/clipping) so
    closed-set accuracy reproduces training_report.txt."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=tflite_path)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    sc, zp = i["quantization"]
    osc, ozp = o["quantization"]
    out = []
    for k in range(len(X)):
        it.set_tensor(i["index"], (X[k:k + 1] / sc + zp).astype(np.int8))
        it.invoke()
        out.append((it.get_tensor(o["index"])[0].astype(np.float64) - ozp) * osc)
    return np.stack(out)


def feat(path, gmin, gmax):
    a, _ = librosa.load(path, sr=m.TARGET_SR)
    a = a[:m.FIXED_AUDIO_LENGTH] if len(a) > m.FIXED_AUDIO_LENGTH else \
        np.pad(a, (0, m.FIXED_AUDIO_LENGTH - len(a)))
    return m.compute_spec(a, m.TARGET_SR, gmin, gmax, 64)


if os.path.exists(FEAT):
    z = np.load(FEAT, allow_pickle=True)
    F = {k: z[k] for k in z.files}
    print("loaded feature cache")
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
    trained = sorted({c for c, _ in lookup.values()})
    F = {}
    for split in ("test", "train"):
        X, lab = [], []
        for fn, s in sorted(splits.items()):
            if s == split and fn in lookup:
                c, p = lookup[fn]
                X.append(feat(p, gmin, gmax))
                lab.append(c)
        F[f"X_{split}"], F[f"lab_{split}"] = np.array(X, np.float32), np.array(lab)
        print(split, len(X))
    nb = sorted(f for f in os.listdir(NONBIRD) if f.endswith(".wav"))[:1200]
    F["X_tier1"] = np.array([feat(os.path.join(NONBIRD, f), gmin, gmax) for f in nb], np.float32)
    unknown = [s for s in sorted(os.listdir(SB30))
               if os.path.isdir(os.path.join(SB30, s)) and s not in trained]
    X, lab = [], []
    for sp in unknown:
        ws = sorted(f for f in os.listdir(os.path.join(SB30, sp)) if f.endswith(".wav"))[:75]
        for f in ws:
            X.append(feat(os.path.join(SB30, sp, f), gmin, gmax))
            lab.append(sp)
    F["X_tier2"], F["lab_tier2"] = np.array(X, np.float32), np.array(lab)
    F["gminmax"] = np.array([gmin, gmax])
    print("tier1", len(F["X_tier1"]), "tier2", len(X), "unknown species:", unknown)
    np.savez(FEAT, **F)

# Optional: rebuild tier 2 from non-ND-licensed recordings only (2026-12-08),
# matching MyGardenBird's own licence policy. Uses the cached gmin/gmax.
# Olive-backed Sunbird (C. jugularis) is excluded: in current taxonomy the
# Sundaic/mainland populations are Ornate Sunbird (C. ornatus), a trained class,
# and 10 of its 17 tier-2 source recordings are MyGardenBird Ornate Sunbird sources.
EXCLUDE_T2 = {"Olive-backed Sunbird"}
if "--exclude-nd" in sys.argv and not F.get("tier2_nond_v2", np.array(False)).item():
    import csv as _csv
    lic = {r["source_id"]: r["cc_license"] for r in _csv.DictReader(
        open("/Volumes/Evo/SEA-BIRD30/metadata/recordings.csv"))}
    gmin, gmax = F["gminmax"]
    trained = {"Asian Koel", "Collared Kingfisher", "Common Iora", "Common Myna",
               "Common Tailorbird", "Coppersmith Barbet", "Large-tailed Nightjar",
               "Ornate Sunbird", "Pied Fantail", "Scarlet-backed Flowerpecker",
               "Spotted Dove", "White-breasted Waterhen", "White-throated Kingfisher",
               "Yellow-vented Bulbul", "Zebra Dove"}
    X, lab = [], []
    for sp in sorted(os.listdir(SB30)):
        if not os.path.isdir(os.path.join(SB30, sp)) or sp in trained or sp in EXCLUDE_T2:
            continue
        ws = sorted(f for f in os.listdir(os.path.join(SB30, sp)) if f.endswith(".wav")
                    and "ND" not in lic.get(f[2:].split("_")[0], "ND"))[:75]
        for f in ws:
            X.append(feat(os.path.join(SB30, sp, f), gmin, gmax))
            lab.append(sp)
    F["X_tier2"], F["lab_tier2"] = np.array(X, np.float32), np.array(lab)
    F["tier2_nond_v2"] = np.array(True)
    print("tier2 rebuilt without ND sources:", len(X), "clips")
    np.savez(FEAT, **F)

rows, summary = [], {}
def int8_full(tfl, X):
    """INT8 pre-softmax logits and penultimate (pooled) embedding, both
    dequantised, read from the FULLY_CONNECTED op's input/output tensors.
    Inputs quantised exactly as evaluate_tflite does (truncating cast)."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=tfl, experimental_preserve_all_tensors=True)
    it.allocate_tensors()
    fc = [o for o in it._get_ops_details() if o["op_name"] == "FULLY_CONNECTED"][-1]
    e_id, l_id = fc["inputs"][0], fc["outputs"][0]
    td = {t["index"]: t for t in it.get_tensor_details()}
    i = it.get_input_details()[0]
    sc, zp = i["quantization"]
    deq = lambda t, v: (v.astype(np.float64) - td[t]["quantization"][1]) * td[t]["quantization"][0]
    o_id = it.get_output_details()[0]["index"]
    L, E, P = [], [], []
    for k in range(len(X)):
        it.set_tensor(i["index"], (X[k:k + 1] / sc + zp).astype(np.int8))
        it.invoke()
        L.append(deq(l_id, it.get_tensor(l_id)[0]))
        E.append(deq(e_id, it.get_tensor(e_id)).reshape(-1))
        P.append(it.get_tensor(o_id)[0].copy())
    return np.stack(L), np.stack(E), np.stack(P)


def score_all(lg_te, em_te, lg_tr, em_tr, y_tr, n_cls, outs):
    means, prec = C.fit_mahalanobis(em_tr, y_tr, n_cls)
    ids = {n: f(lg_te) for n, f in C.SCORE_FNS.items()}
    ids["mahalanobis"] = C.score_mahalanobis(em_te, means, prec)
    res = {}
    for tier, (lg_o, em_o) in outs.items():
        oo = {n: f(lg_o) for n, f in C.SCORE_FNS.items()}
        oo["mahalanobis"] = C.score_mahalanobis(em_o, means, prec)
        res[tier] = {r: (C.auroc(ids[r], oo[r]), C.fpr_at_tpr(ids[r], oo[r], 0.95)) for r in oo}
    return res


for seed, d in DIRS.items():
    rd = os.path.join(RES, d)
    classes = C.get_class_order(rd)
    idx = {c: i for i, c in enumerate(classes)}
    y_te = np.array([idx[c] for c in F["lab_test"]])
    y_tr = np.array([idx[c] for c in F["lab_train"]])
    rep = open(os.path.join(rd, "training_report.txt")).read()
    want_fp, want_i8 = map(float, re.search(r"FP32: ([\d.]+)% \| INT8: ([\d.]+)%", rep).groups())
    tfl = os.path.join(rd, "model_int8.tflite")
    cache = os.path.join(OUT, f"int8_outputs_seed{seed}.npz")
    if os.path.exists(cache):
        z = np.load(cache); o8 = {k: z[k] for k in z.files}
    else:
        o8 = {}
        for part in ("test", "train", "tier1", "tier2"):
            o8[f"lg_{part}"], o8[f"em_{part}"], o8[f"p_{part}"] = int8_full(tfl, F[f"X_{part}"])
        np.savez(cache, **o8)
    # Recorded accuracy comes from the default interpreter (XNNPACK delegate);
    # reading intermediate tensors needs experimental_preserve_all_tensors,
    # which runs the reference kernels and can flip a borderline clip. Check
    # the pipeline with the default interpreter, report the agreement.
    if "p_default" not in o8:
        o8["p_default"] = int8_probs(tfl, F["X_test"])
        np.savez(cache, **o8)
    acc_i8 = 100 * np.mean(o8["p_default"].argmax(1) == y_te)
    acc_ref = 100 * np.mean(o8["p_test"].argmax(1) == y_te)
    agree = 100 * np.mean(o8["p_default"].argmax(1) == o8["p_test"].argmax(1))
    print(f"seed {seed}: INT8 {acc_i8:.2f} (report {want_i8}); reference-kernel {acc_ref:.2f}, argmax agreement {agree:.2f}%")
    assert abs(acc_i8 - want_i8) < 0.06, "front-end mismatch (INT8)"
    res = score_all(o8["lg_test"], o8["em_test"], o8["lg_train"], o8["em_train"], y_tr, len(classes),
                    {t: (o8[f"lg_{t}"], o8[f"em_{t}"]) for t in ("tier1", "tier2")})
    for tier, rr in res.items():
        for rule, (au, fp) in rr.items():
            rows.append({"seed": seed, "tier": tier, "precision": "int8", "rule": rule, "auroc": au, "fpr95": fp})
    kp = os.path.join(rd, "model_fp32.keras")
    if os.path.exists(kp):
        lg_te, em_te = C.fp32_logits_and_embeddings(kp, F["X_test"])
        acc_fp = 100 * np.mean(lg_te.argmax(1) == y_te)
        print(f"seed {seed}: FP32 {acc_fp:.2f} (report {want_fp})")
        assert abs(acc_fp - want_fp) < 0.06, "front-end mismatch (FP32)"
        lg_tr, em_tr = C.fp32_logits_and_embeddings(kp, F["X_train"])
        outs = {t: C.fp32_logits_and_embeddings(kp, F[f"X_{t}"]) for t in ("tier1", "tier2")}
        res = score_all(lg_te, em_te, lg_tr, em_tr, y_tr, len(classes), outs)
        for tier, rr in res.items():
            for rule, (au, fp) in rr.items():
                rows.append({"seed": seed, "tier": tier, "precision": "fp32", "rule": rule, "auroc": au, "fpr95": fp})

with open(os.path.join(OUT, "osr_15sp_metrics.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("\nmean +/- sd over seeds (INT8: 5 seeds; FP32: seeds with a saved .keras)")
keys = sorted({(r["tier"], r["precision"], r["rule"]) for r in rows})
for k in keys:
    a = np.array([r["auroc"] for r in rows if (r["tier"], r["precision"], r["rule"]) == k])
    f = np.array([r["fpr95"] for r in rows if (r["tier"], r["precision"], r["rule"]) == k])
    summary["/".join(k)] = [a.mean(), a.std(ddof=1), f.mean(), f.std(ddof=1), len(a)]
    print(f"{k[0]} {k[1]:4s} {k[2]:12s} n={len(a)} AUROC {a.mean():.3f} ± {a.std(ddof=1):.3f}  FPR95 {f.mean():.3f} ± {f.std(ddof=1):.3f}")
json.dump(summary, open(os.path.join(OUT, "osr_15sp_summary.json"), "w"), indent=1)
