"""SNR-tercile error rates for 1o on fifteen-class v2.0, pooled over five seeds.
Reuses make_confusion_1o_15sp.py's cached per-seed test predictions (same
sorted test-filename order); per-clip SNR from v2.0 clips.csv. No inference."""
import csv, os, sys, numpy as np
sys.path.insert(0, "../develop")
CACHE = "/home/muneim/Dropbox/Paper4_MynaNet_JAIADS/confusion_1o_15sp_cache.npz"
META = "/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/"
FLAT = "/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz"
z = np.load(CACHE, allow_pickle=True); y = z["y"]
import importlib.util as _u
_spec = _u.spec_from_file_location("conf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_confusion_1o_15sp.py"))
# canonical seed -> dir map is defined in make_confusion_1o_15sp.py; read it textually to avoid running it
_src = open(_spec.origin).read()
_ns = {}; exec(_src[_src.index("B = ("):_src.index("CACHE =")], _ns)
_pc = np.load(CACHE.replace("_cache.npz", "_preds.npz"))
preds = {s: _pc[d] for s, d in _ns["DIRS"].items()}
splits = {}
for line in open(META + "splits_mip_80_10_10_sitegrouped.csv"):
    line = line.strip()
    if not line or line.startswith("#"): continue
    k, s = [t.strip() for t in line.split(",", 1)]
    if k in ("filename", "file_id"): continue
    k = k.lower(); k = k if k.endswith(".wav") else k + ".wav"; splits[k] = s
have = {f for c in os.listdir(FLAT) if os.path.isdir(os.path.join(FLAT, c)) for f in os.listdir(os.path.join(FLAT, c))}
test = [f for f, s in sorted(splits.items()) if s == "test" and f in have]
assert len(test) == len(y), (len(test), len(y))
snr = {r["file_id"].lower(): float(r["snr_db"]) for r in csv.DictReader(open(META + "clips.csv"))}
v = np.array([snr[f[:-4]] for f in test])
lo, hi = np.percentile(v, [100 / 3, 200 / 3])
print(f"n={len(v)} median SNR {np.median(v):.1f} dB, tercile cuts {lo:.1f} / {hi:.1f} dB")
for name, m in (("Low", v <= lo), ("Mid", (v > lo) & (v <= hi)), ("High", v > hi)):
    accs = [100 * np.mean(preds[s][m] == y[m]) for s in sorted(preds)]
    print(f"{name}: n={m.sum()} acc {np.mean(accs):.1f} +/- {np.std(accs, ddof=1):.1f}  err {100-np.mean(accs):.1f}")
