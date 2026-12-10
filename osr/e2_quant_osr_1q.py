"""
E2 (1q variant) -- Does INT8 post-training quantisation degrade OOD
detection more than it degrades closed-set accuracy, for MynaNet 1q
(16-mel front end)?

Adapted from e2_quant_osr.py (1o's original). Same hypothesis, same
COMPARABLE scoring rules (MSP, entropy -- probability-vector-based, valid
across both FP32 and INT8 paths regardless of the softmax-before-int8
asymmetry), same int8_logits()/fp32_logits_and_embeddings() from
osr_common (both are backbone/head functions, unchanged since 1q shares
1o's exact Dense(12)+Softmax head). Only feature extraction differs -- see
e1_osr_posthoc_1q.py's docstring for why 1q needs its own featurisation
path (per-clip normalisation, no gmin/gmax, different front-end constants).

Example:
  python3 e2_quant_osr_1q.py --run_dir ... --flat_dir ... --splits_csv ... \
      --ood_species_dir ... --ood_nonbird_dir /Volumes/Evo/seabad/negative
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osr_common as C
from e1_osr_posthoc_1q import read_split

COMPARABLE = ["msp", "entropy"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--flat_dir", required=True)
    p.add_argument("--splits_csv", required=True)
    p.add_argument("--ood_species_dir", default=None)
    p.add_argument("--ood_nonbird_dir", default=None)
    p.add_argument("--ood_breadth_dir", default=None)
    p.add_argument("--n_mels", type=int, default=16)
    p.add_argument("--limit_ood_per_class", type=int, default=None)
    p.add_argument("--limit_nonbird", type=int, default=1200)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def prob_scores(probs):
    p = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    return {
        "msp": p.max(axis=1),
        "entropy": (p * np.log(p + 1e-12)).sum(axis=1),
    }


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(args.run_dir, "osr")
    os.makedirs(out_dir, exist_ok=True)

    keras_path = os.path.join(args.run_dir, "model_fp32.keras")
    tflite_path = os.path.join(args.run_dir, "model_int8.tflite")
    for p in (keras_path, tflite_path):
        if not os.path.exists(p):
            sys.exit(f"ERROR: {p} not found.")

    split = read_split(args.splits_csv)
    test_ids = {k + '.wav' for k, v in split.items() if v == 'test'}

    print("[ID] featurising held-out test clips...")
    X_id, lab_id, _ = C.featurise_dir_1q(args.flat_dir, args.n_mels,
                                          allowed_files=test_ids)
    classes = C.get_class_order(args.run_dir)
    assert set(classes) == set(lab_id), (
        f"class mismatch between training_report.txt ({sorted(classes)}) "
        f"and featurised clips ({sorted(set(lab_id))})"
    )
    y_id = np.array([classes.index(l) for l in lab_id])

    tiers = {}
    if args.ood_nonbird_dir:
        print("[OOD tier-1] non-bird...")
        tiers["tier1_nonbird"], _ = C.featurise_flat_1q(
            args.ood_nonbird_dir, args.n_mels, limit=args.limit_nonbird)
    if args.ood_species_dir:
        print("[OOD tier-2] unknown species...")
        tiers["tier2_unknown_species"], _, _ = C.featurise_dir_1q(
            args.ood_species_dir, args.n_mels,
            limit_per_class=args.limit_ood_per_class)
    if args.ood_breadth_dir:
        print("[OOD tier-3] breadth...")
        tiers["tier3_breadth"], _, _ = C.featurise_dir_1q(
            args.ood_breadth_dir, args.n_mels,
            limit_per_class=args.limit_ood_per_class)
    if not tiers:
        sys.exit("ERROR: no OOD tier supplied.")

    print("\nFP32 inference...")
    lg_id, _ = C.fp32_logits_and_embeddings(keras_path, X_id)
    fp32_acc = float((lg_id.argmax(axis=1) == y_id).mean() * 100)
    fp32_id = prob_scores(C._softmax(lg_id))

    print("INT8 inference (per-clip interpreter, slower)...")
    pr_id_q = C.int8_logits(tflite_path, X_id)
    int8_acc = float((pr_id_q.argmax(axis=1) == y_id).mean() * 100)
    int8_id = prob_scores(pr_id_q)

    print(f"\nclosed-set: FP32 {fp32_acc:.2f}%  INT8 {int8_acc:.2f}%  "
          f"delta {int8_acc - fp32_acc:+.2f} pp")

    rows = []
    for tier, X in tiers.items():
        print(f"\n--- {tier} ({len(X)} clips) ---")
        lg_o, _ = C.fp32_logits_and_embeddings(keras_path, X)
        fp32_o = prob_scores(C._softmax(lg_o))
        pr_o_q = C.int8_logits(tflite_path, X)
        int8_o = prob_scores(pr_o_q)

        for name in COMPARABLE:
            a = C.evaluate_scores(fp32_id[name], fp32_o[name], args.n_boot)
            b = C.evaluate_scores(int8_id[name], int8_o[name], args.n_boot)
            d_auroc = b["auroc"] - a["auroc"]
            d_fpr = b["fpr_at_95tpr"] - a["fpr_at_95tpr"]
            rows.append({
                "tier": tier, "score": name,
                "fp32_auroc": a["auroc"], "int8_auroc": b["auroc"],
                "delta_auroc": d_auroc,
                "fp32_auroc_ci_lo": a["auroc_ci_lo"], "fp32_auroc_ci_hi": a["auroc_ci_hi"],
                "int8_auroc_ci_lo": b["auroc_ci_lo"], "int8_auroc_ci_hi": b["auroc_ci_hi"],
                "fp32_fpr95": a["fpr_at_95tpr"], "int8_fpr95": b["fpr_at_95tpr"],
                "delta_fpr95": d_fpr,
                "fp32_closed_acc": fp32_acc, "int8_closed_acc": int8_acc,
                "delta_closed_acc_pp": int8_acc - fp32_acc,
                "n_id": a["n_id"], "n_ood": a["n_ood"],
            })
            ci_disjoint = (a["auroc_ci_lo"] > b["auroc_ci_hi"]
                           or b["auroc_ci_lo"] > a["auroc_ci_hi"])
            print(f"  {name:9s} FP32 {a['auroc']:.4f} -> INT8 {b['auroc']:.4f} "
                  f"(delta {d_auroc:+.4f}){'  [CIs disjoint]' if ci_disjoint else ''}")

    csv_path = os.path.join(out_dir, "e2_quant_osr.csv")
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "delta_closed_acc_pp": int8_acc - fp32_acc,
        "mean_delta_auroc": float(np.mean([r["delta_auroc"] for r in rows])),
        "worst_delta_auroc": float(np.min([r["delta_auroc"] for r in rows])),
        "interpretation": (
            "If |mean_delta_auroc| is materially larger than the closed-set "
            "accuracy delta implies, INT8 quantisation costs open-set "
            "capability that closed-set accuracy does not reveal."
        ),
    }
    with open(os.path.join(out_dir, "e2_summary.json"), 'w') as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n✓ {csv_path}")
    print(f"  closed-set delta {summary['delta_closed_acc_pp']:+.2f} pp | "
          f"mean AUROC delta {summary['mean_delta_auroc']:+.4f}")


if __name__ == "__main__":
    main()
