#!/usr/bin/env python3
"""
Aggregate the fresh 12-species campaign across both develop result trees:
results_mygardenbird_1_linux/ (1a-1o) and results_mygardenbird_1q_linux/ (1q).

Why this exists
---------------
Same traps as aggregate_14sp.py, plus one more specific to this campaign:

1. **Mixed tagged/untagged directory names.** The `{n_classes}sp_` naming
   fix (2026-08-26) only applies to runs launched AFTER the patch. 1a-1i's
   12sp/mels64 runs predate it and sit in untagged dirs indistinguishable
   by name alone from a 14sp run. Species count is therefore verified
   directly from `training_report.txt`'s "Number of Classes:" line (present
   in every run, unlike the per-class report presence/absence trick
   aggregate_14sp.py had to use) rather than trusted from the path.

2. **Two mel resolutions in flight** (16 and 64) for 1o and 1q specifically
   — kept as separate rows, never averaged together.

3. **Two output formats** — most scripts write classification_report_{int8,fp32}.txt;
   1n writes only results_summary.txt (same as the 14sp case, kept here for
   when/if 1n gets a 12sp run).

Usage:  python3 aggregate_12sp.py [--csv out.csv]
"""

import argparse
import os
import re
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TREES = [
    os.path.join(HERE, "results_mygardenbird_1_linux"),
    os.path.join(HERE, "results_mygardenbird_1q_linux"),
]
# Matches both untagged (1a-1i, pre-patch) and tagged (1j-1o, 1q, post-patch) dirs.
RUN_RE = re.compile(
    r"^(1[a-z])_[a-z0-9_]+?_(?:(\d+)sp_)?mels(\d+)_drop05_rand(\d+)_warm70_"
    r"mixup0\.2_split80[:_]10[:_]10_linux$")
EXPECT_SEEDS = ["42", "100", "786", "7", "2020"]


def read_acc(run):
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
    p = os.path.join(run, "training_report.txt")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            m = re.match(r"Number of Classes:\s*(\d+)", line.strip())
            if m:
                return int(m.group(1))
    return None


def fmt(v):
    if not v:
        return "--"
    if len(v) == 1:
        return "%.2f" % v[0]
    return "%.2f +/- %.2f" % (st.mean(v), st.stdev(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    res, unverified = defaultdict(dict), []
    for tree in TREES:
        if not os.path.isdir(tree):
            continue
        for d in sorted(os.listdir(tree)):
            m = RUN_RE.match(d)
            if not m:
                continue
            run = os.path.join(tree, d)
            got = read_acc(run)
            if not got:
                continue
            mdl, tag_mels, mels, seed = m.groups()
            sc = species_count(run)
            if sc is None:
                unverified.append(d)
                continue
            if sc != 12:
                continue  # a 14sp run in the same namespace — not this table
            key = (mdl, mels)
            res[key][seed] = got

    print("12-species campaign — mels16/mels64, both result trees\n")
    print("%-4s %-6s %-3s %-20s %-20s %s" % ("mdl", "mels", "n", "INT8", "FP32", "missing seeds"))
    rows = []
    for (mdl, mels), seeds in res.items():
        i = [v["int8"] for v in seeds.values() if "int8" in v]
        f = [v["fp32"] for v in seeds.values() if "fp32" in v]
        miss = [s for s in EXPECT_SEEDS if s not in seeds]
        rows.append((st.mean(i) if i else -1, mdl, mels, len(i), fmt(i), fmt(f),
                     ",".join(miss) or "-"))
    for _, mdl, mels, n, i, f, miss in sorted(rows, reverse=True):
        print("%-4s %-6s %-3d %-20s %-20s %s" % (mdl, mels, n, i, f, miss))

    done = sum(1 for r in rows if r[6] == "-")
    print("\n%d/%d (model, mel-res) cells complete at n=5." % (done, len(rows)))
    if unverified:
        print("species count unverifiable (no training_report.txt): %s"
              % ", ".join(sorted(unverified)))

    if a.csv:
        with open(a.csv, "w") as fh:
            fh.write("model,mels,n_int8,int8_mean,int8_sd,fp32_mean,fp32_sd,missing\n")
            for _, mdl, mels, n, i, f, miss in sorted(rows, reverse=True):
                iv = [v["int8"] for v in res[(mdl, mels)].values() if "int8" in v]
                fv = [v["fp32"] for v in res[(mdl, mels)].values() if "fp32" in v]
                fh.write("%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%s\n" % (
                    mdl, mels, n,
                    st.mean(iv) if iv else 0, st.stdev(iv) if len(iv) > 1 else 0,
                    st.mean(fv) if fv else 0, st.stdev(fv) if len(fv) > 1 else 0,
                    miss))
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
