"""
E1 -- Post-hoc open-set recognition on the trained MynaNet (1o).

Scores the existing FP32 model with five OOD rules (MSP, temperature-scaled
MSP, max-logit, energy, entropy) plus Mahalanobis on the penultimate
embedding, against up to three OOD tiers:

  tier-1  non-bird environmental  (SEABAD negatives)
  tier-2  unknown bird species    (MyGardenBird-Plus: Common Myna, Zebra Dove)
  tier-3  unknown bird breadth    (the 27-species reduced-count pool)

No retraining, no architecture change: only the interpretation of the
existing output vector changes, so the resulting open-set capability costs
zero additional flash and zero additional latency.

Writes per-clip scores (so E3 can reuse them without recomputing) and a
per-tier metric summary.

Example:
  python3 e1_osr_posthoc.py \
      --run_dir  .../1o_..._rand42_..._linux \
      --flat_dir /Volumes/Evo/MYGARDENBIRD/mygardenbird16khz \
      --splits_csv .../splits_mip_80_10_10.csv \
      --ood_species_dir /path/to/mygardenbirdplus16khz \
      --ood_nonbird_dir /path/to/seabad/negatives
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import osr_common as C


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True,
                   help="Trained 1o run dir containing model_fp32.keras")
    p.add_argument("--flat_dir", required=True,
                   help="12-species core corpus (class subdirs)")
    p.add_argument("--splits_csv", required=True,
                   help="Split CSV -- defines the held-out ID test clips")
    p.add_argument("--ood_species_dir", default=None,
                   help="tier-2: unknown-species dir (class subdirs)")
    p.add_argument("--ood_nonbird_dir", default=None,
                   help="tier-1: non-bird clips (flat dir of .wav)")
    p.add_argument("--ood_breadth_dir", default=None,
                   help="tier-3: 27-species pool (class subdirs)")
    p.add_argument("--n_mels", type=int, default=64)
    p.add_argument("--limit_ood_per_class", type=int, default=None)
    p.add_argument("--limit_nonbird", type=int, default=1200)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def read_split(splits_csv):
    """Return {file_id -> split}. Tolerates the '# split_ratio=...' header."""
    m = {}
    with open(splits_csv) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('file_id'):
                continue
            parts = line.split(',')
            if len(parts) >= 2:
                m[parts[0].strip()] = parts[1].strip()
    return m


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(args.run_dir, "osr")
    os.makedirs(out_dir, exist_ok=True)

    keras_path = os.path.join(args.run_dir, "model_fp32.keras")
    if not os.path.exists(keras_path):
        sys.exit(
            f"ERROR: {keras_path} not found.\n"
            "The canonical 1o result dirs were pruned of weights; re-run\n"
            "run_osr_retrain.sh first to regenerate model artifacts."
        )

    gmin, gmax = C.get_global_stats(args.run_dir, args.flat_dir,
                                    args.splits_csv, args.n_mels)

    split = read_split(args.splits_csv)
    train_ids = {k + '.wav' for k, v in split.items() if v == 'train'}
    test_ids = {k + '.wav' for k, v in split.items() if v == 'test'}
    print(f"Split: {len(train_ids)} train / {len(test_ids)} test clips")

    # ---- ID: held-out test clips of the 12 known species -------------
    print("\n[ID] featurising held-out test clips...")
    X_id, lab_id, _ = C.featurise_dir(args.flat_dir, gmin, gmax,
                                      args.n_mels, allowed_files=test_ids)
    # NOT sorted(set(lab_id)) -- the trained model's class-index order is
    # not alphabetical (see osr_common.get_class_order's docstring). Using
    # the wrong order here silently produced 0.14% closed-set accuracy on
    # a model that reproduces at 94.72%.
    classes = C.get_class_order(args.run_dir)
    assert set(classes) == set(lab_id), (
        f"class mismatch between training_report.txt ({sorted(classes)}) "
        f"and featurised clips ({sorted(set(lab_id))})"
    )
    cls_idx = {c: i for i, c in enumerate(classes)}
    y_id = np.array([cls_idx[l] for l in lab_id])
    print(f"  {len(X_id)} clips over {len(classes)} classes")

    # ---- ID train, for fitting Mahalanobis ---------------------------
    print("\n[ID-train] featurising for Mahalanobis fit...")
    X_tr, lab_tr, _ = C.featurise_dir(args.flat_dir, gmin, gmax,
                                      args.n_mels, allowed_files=train_ids)
    y_tr = np.array([cls_idx[l] for l in lab_tr])

    print("\nRunning FP32 inference...")
    lg_id, em_id = C.fp32_logits_and_embeddings(keras_path, X_id)
    lg_tr, em_tr = C.fp32_logits_and_embeddings(keras_path, X_tr)

    closed_acc = float((lg_id.argmax(axis=1) == y_id).mean() * 100)
    print(f"  closed-set FP32 accuracy on test split: {closed_acc:.2f}%")

    means, prec = C.fit_mahalanobis(em_tr, y_tr, len(classes))

    # ---- OOD tiers ---------------------------------------------------
    tiers = {}
    if args.ood_nonbird_dir:
        print("\n[OOD tier-1] non-bird environmental...")
        X, _ = C.featurise_flat(args.ood_nonbird_dir, gmin, gmax,
                                args.n_mels, limit=args.limit_nonbird)
        tiers["tier1_nonbird"] = X
    if args.ood_species_dir:
        print("\n[OOD tier-2] unknown bird species...")
        X, lab, _ = C.featurise_dir(args.ood_species_dir, gmin, gmax, args.n_mels,
                                    limit_per_class=args.limit_ood_per_class)
        tiers["tier2_unknown_species"] = X
        tiers["_tier2_labels"] = lab
    if args.ood_breadth_dir:
        print("\n[OOD tier-3] unknown-species breadth pool...")
        X, lab, _ = C.featurise_dir(args.ood_breadth_dir, gmin, gmax, args.n_mels,
                                    limit_per_class=args.limit_ood_per_class)
        tiers["tier3_breadth"] = X
        tiers["_tier3_labels"] = lab

    if not any(k for k in tiers if not k.startswith('_')):
        sys.exit("ERROR: no OOD tier supplied. Pass at least one --ood_*_dir.")

    # ---- score every tier under every rule ---------------------------
    id_scores = {n: fn(lg_id) for n, fn in C.SCORE_FNS.items()}
    id_scores["mahalanobis"] = C.score_mahalanobis(em_id, means, prec)

    rows = []
    per_clip = {"id": {n: s.tolist() for n, s in id_scores.items()}}

    for tier in [t for t in tiers if not t.startswith('_')]:
        print(f"\nScoring {tier} ({len(tiers[tier])} clips)...")
        lg_o, em_o = C.fp32_logits_and_embeddings(keras_path, tiers[tier])
        o_scores = {n: fn(lg_o) for n, fn in C.SCORE_FNS.items()}
        o_scores["mahalanobis"] = C.score_mahalanobis(em_o, means, prec)
        per_clip[tier] = {n: s.tolist() for n, s in o_scores.items()}

        for name in o_scores:
            m = C.evaluate_scores(id_scores[name], o_scores[name], args.n_boot)
            m.update({"tier": tier, "score": name,
                      "closed_set_acc": closed_acc})
            rows.append(m)
            print(f"  {name:14s} AUROC={m['auroc']:.4f} "
                  f"[{m['auroc_ci_lo']:.4f},{m['auroc_ci_hi']:.4f}] "
                  f"FPR@95={m['fpr_at_95tpr']:.4f}")

        # Per-species rejection breakdown -- the headline for tier-3.
        lab_key = f"_{tier.split('_')[0]}_labels"
        if lab_key in tiers:
            labs = np.array(tiers[lab_key])
            thr = np.percentile(id_scores["energy"], 5)
            brk = {sp: float((o_scores["energy"][labs == sp] < thr).mean())
                   for sp in sorted(set(labs))}
            with open(os.path.join(out_dir, f"perspecies_{tier}.json"), 'w') as fh:
                json.dump(brk, fh, indent=2)
            print(f"  per-species rejection @95%TPR written "
                  f"({len(brk)} species)")

    import csv
    csv_path = os.path.join(out_dir, "e1_osr_metrics.csv")
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(out_dir, "e1_scores_perclip.json"), 'w') as fh:
        json.dump(per_clip, fh)

    print(f"\n✓ metrics  -> {csv_path}")
    print(f"✓ perclip  -> {os.path.join(out_dir, 'e1_scores_perclip.json')}")


if __name__ == "__main__":
    main()
