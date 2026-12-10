"""
E3 -- Deployment operating points under realistic base rates.

A field biologger sees mostly non-target audio. If 99% of 3-second windows
contain no target species, a classifier with excellent AUROC can still emit
mostly false detections, because precision depends on the PRIOR, not just on
the score distribution. This experiment converts E1's scores into the one
number a deployment actually needs: the confidence threshold, and the
precision/recall it buys at a stated target:non-target ratio.

Reuses e1_scores_perclip.json -- no model inference, runs in seconds.

Outputs a threshold sweep and, for each base rate, the threshold maximising
F1 plus the threshold achieving >=0.95 precision (the "few false alarms"
operating point a field deployment usually wants).

Example:
  python3 e3_threshold_ops.py --run_dir ... --score energy \
      --tier tier2_unknown_species --base_rates 1:10 1:100 1:1000
"""

import argparse
import csv
import json
import os
import sys

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--scores_json", default=None,
                   help="defaults to <run_dir>/osr/e1_scores_perclip.json")
    p.add_argument("--score", default="energy",
                   help="scoring rule from E1 (msp, energy, mahalanobis, ...)")
    p.add_argument("--tier", default=None,
                   help="OOD tier to use; default = all non-ID tiers pooled")
    p.add_argument("--base_rates", nargs="+", default=["1:10", "1:100", "1:1000"],
                   help="target:non-target window ratios")
    p.add_argument("--n_thresholds", type=int, default=400)
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(args.run_dir, "osr")
    os.makedirs(out_dir, exist_ok=True)

    path = args.scores_json or os.path.join(out_dir, "e1_scores_perclip.json")
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found. Run e1_osr_posthoc.py first.")
    with open(path) as fh:
        data = json.load(fh)

    if args.score not in data["id"]:
        sys.exit(f"ERROR: score '{args.score}' not in E1 output. "
                 f"Available: {sorted(data['id'])}")

    id_s = np.array(data["id"][args.score])
    tiers = [t for t in data if t != "id"]
    use = [args.tier] if args.tier else tiers
    for t in use:
        if t not in data:
            sys.exit(f"ERROR: tier '{t}' not in E1 output. Available: {tiers}")
    ood_s = np.concatenate([np.array(data[t][args.score]) for t in use])

    print(f"score={args.score}  tiers={use}")
    print(f"  ID  n={len(id_s)}   OOD n={len(ood_s)}")

    lo = min(id_s.min(), ood_s.min())
    hi = max(id_s.max(), ood_s.max())
    thresholds = np.linspace(lo, hi, args.n_thresholds)

    rows = []
    for ratio in args.base_rates:
        a, b = ratio.split(":")
        # Weight each OOD clip so the effective prior matches the stated ratio.
        w = (float(b) / float(a)) * (len(id_s) / len(ood_s))
        for thr in thresholds:
            tp = float((id_s >= thr).sum())
            fn = float((id_s < thr).sum())
            fp = float((ood_s >= thr).sum()) * w
            recall = tp / (tp + fn) if tp + fn else 0.0
            precision = tp / (tp + fp) if tp + fp else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall else 0.0)
            rows.append({
                "base_rate": ratio, "threshold": float(thr),
                "precision": precision, "recall": recall, "f1": f1,
                "false_alarms_per_1000_windows": (
                    fp / (len(id_s) + len(ood_s) * w) * 1000),
            })

    csv_path = os.path.join(out_dir, f"e3_threshold_sweep_{args.score}.csv")
    with open(csv_path, 'w', newline='') as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w_.writeheader()
        w_.writerows(rows)

    print(f"\nRecommended operating points ({args.score}):")
    recs = {}
    for ratio in args.base_rates:
        sub = [r for r in rows if r["base_rate"] == ratio]
        best_f1 = max(sub, key=lambda r: r["f1"])
        hi_prec = [r for r in sub if r["precision"] >= 0.95]
        best_p = max(hi_prec, key=lambda r: r["recall"]) if hi_prec else None
        recs[ratio] = {"max_f1": best_f1,
                       "precision_95": best_p}
        print(f"\n  base rate {ratio}")
        print(f"    max-F1     thr={best_f1['threshold']:.4f} "
              f"P={best_f1['precision']:.3f} R={best_f1['recall']:.3f} "
              f"F1={best_f1['f1']:.3f}")
        if best_p:
            print(f"    P>=0.95    thr={best_p['threshold']:.4f} "
                  f"R={best_p['recall']:.3f}")
        else:
            print("    P>=0.95    UNREACHABLE at this base rate "
                  "-- report this, it is a real deployment finding")

    with open(os.path.join(out_dir, f"e3_operating_points_{args.score}.json"), 'w') as fh:
        json.dump(recs, fh, indent=2)
    print(f"\n✓ {csv_path}")


if __name__ == "__main__":
    main()
