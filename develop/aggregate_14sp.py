#!/usr/bin/env python3
"""
Aggregate the 14-species / 64x184 batch in develop/results_mygardenbird_1_linux/.

Why this exists
---------------
Two traps make hand-aggregation unreliable here:

1. **Two output formats.** Most 1x scripts write `classification_report_{int8,fp32}.txt`;
   `1n_wrennet_adaptivefreq` writes only `results_summary.txt`. Reading just the first
   format silently drops 1n and makes it look like INT8 conversion failed (it has not).

2. **Untagged directory names.** The Phase-1 batch passes `--flat_dir .../mygardenbird14_16khz`
   but the run scripts derive the output directory name from their own defaults, so the
   dirs read `1a_..._mels64_...` with no `14sp` marker — indistinguishable at a glance
   from a 12-species run. This script therefore VERIFIES species count per run by looking
   for Common Myna / Zebra Dove (the two species that 14sp adds over 12sp) rather than
   trusting the path, and reports any run it cannot verify.

Usage:  python3 aggregate_14sp.py [--csv out.csv]
"""

import argparse
import os
import re
import statistics as st
from collections import defaultdict

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results_mygardenbird_1_linux")
RUN_RE = re.compile(
    r"^(1[a-z])_[a-z_0-9]+_mels64_drop05_rand(\d+)_warm70_mixup0\.2_"
    r"split80[:_]10[:_]10_linux$")
EXPECT_SEEDS = ["42", "100", "786", "7", "2020"]


def read_acc(run):
    """Return {'int8': x, 'fp32': y} from either output format."""
    got = {}
    for prec in ("int8", "fp32"):
        p = os.path.join(run, "classification_report_%s.txt" % prec)
        if os.path.exists(p):
            for line in open(p):
                t = line.split()
                if t and t[0] == "accuracy":
                    got[prec] = float(t[1]) * 100
    s = os.path.join(run, "results_summary.txt")
    if os.path.exists(s):
        for line in open(s):
            m = re.match(r"(FP32|INT8):\s*([0-9.]+)%", line.strip())
            if m:
                got.setdefault(m.group(1).lower(), float(m.group(2)))
    return got


def species_count(run):
    """14 if Common Myna / Zebra Dove present, 12 if a report exists without them."""
    for fn in ("classification_report_int8.txt", "classification_report_fp32.txt"):
        p = os.path.join(run, fn)
        if os.path.exists(p):
            txt = open(p, encoding="utf-8", errors="ignore").read().lower()
            if "myna" in txt or "zebra" in txt:
                return 14
            return 12
    return None  # 1n-style: no per-class report, cannot verify


def input_shape(run):
    p = os.path.join(run, "model_summary.txt")
    if not os.path.exists(p):
        return None
    m = re.search(r"\(None, (\d+), (\d+), 1\)",
                  open(p, encoding="utf-8", errors="ignore").read())
    return "%sx%s" % (m.group(1), m.group(2)) if m else None


def fmt(v):
    if not v:
        return "--"
    if len(v) == 1:
        return "%.2f" % v[0]
    return "%.2f ± %.2f" % (st.mean(v), st.stdev(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    res, meta, unverified = defaultdict(dict), {}, []
    for d in sorted(os.listdir(RESULTS)):
        m = RUN_RE.match(d)
        if not m:
            continue
        run = os.path.join(RESULTS, d)
        got = read_acc(run)
        if not got:
            continue
        sc, ish = species_count(run), input_shape(run)
        if sc is not None and sc != 14:
            # A 12-species run sitting in the same untagged namespace. Excluded:
            # averaging it with 14sp runs silently produces a meaningless number.
            print("!! EXCLUDED %s — reports %d species, not 14" % (d, sc))
            continue
        res[m.group(1)][m.group(2)] = got
        meta.setdefault(m.group(1), (sc, ish))
        if sc is None:
            unverified.append(d)

    shapes = {v[1] for v in meta.values() if v[1]}
    print("14-species / 64x184 batch — %s\n" % (", ".join(sorted(shapes)) or "shape n/a"))
    print("%-4s %-3s %-16s %-16s %-8s %s" % ("mdl", "n", "INT8", "FP32", "sp", "missing seeds"))
    rows = []
    for mdl, seeds in res.items():
        i = [v["int8"] for v in seeds.values() if "int8" in v]
        f = [v["fp32"] for v in seeds.values() if "fp32" in v]
        miss = [s for s in EXPECT_SEEDS if s not in seeds]
        rows.append((st.mean(i) if i else -1, mdl, len(i), fmt(i), fmt(f),
                     meta[mdl][0], ",".join(miss) or "-"))
    for _, mdl, n, i, f, sc, miss in sorted(rows, reverse=True):
        print("%-4s %-3d %-16s %-16s %-8s %s"
              % (mdl, n, i, f, sc if sc else "?", miss))

    done = sum(1 for r in rows if r[6] == "-")
    print("\n%d/%d models complete at n=5." % (done, len(rows)))
    if unverified:
        print("species count unverifiable (no per-class report): %s"
              % ", ".join(sorted({u.split('_')[0] for u in unverified})))

    if a.csv:
        with open(a.csv, "w") as fh:
            fh.write("model,n_int8,int8_mean,int8_sd,fp32_mean,fp32_sd,species,missing\n")
            for _, mdl, n, i, f, sc, miss in sorted(rows, reverse=True):
                iv = [v["int8"] for v in res[mdl].values() if "int8" in v]
                fv = [v["fp32"] for v in res[mdl].values() if "fp32" in v]
                fh.write("%s,%d,%.4f,%.4f,%.4f,%.4f,%s,%s\n" % (
                    mdl, n,
                    st.mean(iv) if iv else 0, st.stdev(iv) if len(iv) > 1 else 0,
                    st.mean(fv) if fv else 0, st.stdev(fv) if len(fv) > 1 else 0,
                    sc or "?", miss))
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
