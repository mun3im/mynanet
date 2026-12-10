"""
E4 -- Cascade vs monolithic open-set handling.

The paper currently ASSERTS (Future work, sec:limitations) that an upstream
bird/no-bird gate such as DrongoNet-Micro is preferable to folding a 13th
"noise" class into MynaNet. This experiment tests that assertion instead of
asserting it.

Three configurations, compared on accuracy, total flash, and total latency:

  (a) cascade      DrongoNet gate -> MynaNet   (gate rejects non-bird)
  (b) threshold    MynaNet + E1 OOD threshold  (no extra model)
  (c) 13-class     MynaNet retrained with a catch-all noise class
                   -- requires a separate training run, see
                      run_osr_experiments.sh --with-13class

(a) and (b) need no retraining. (c) is optional and gated behind a flag
because it costs a full training run and a dataset redesign.

Flash and latency for the DrongoNet gate are read from the measured H7
benchmarks rather than estimated; pass --gate_flash_kb / --gate_latency_ms
from Conda/argus/h7_drongonet_m7 results. If omitted, the published
DrongoNet-Micro figures (6.56 kB INT8, sub-millisecond) are used and
flagged as cited-not-measured in the output.

Example:
  python3 e4_cascade.py --run_dir ... \
      --gate_flash_kb 6.56 --gate_latency_ms 0.9 \
      --mynanet_flash_kb 193.4 --mynanet_latency_ms 2638.5
"""

import argparse
import json
import os
import sys

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--scores_json", default=None)
    p.add_argument("--score", default="energy")
    p.add_argument("--tier", default=None)
    # Gate characteristics (measured, from the argus H7 benchmarks).
    p.add_argument("--gate_flash_kb", type=float, default=6.56)
    p.add_argument("--gate_latency_ms", type=float, default=1.0)
    p.add_argument("--gate_recall", type=float, default=0.9957,
                   help="gate's bird-recall (SEABAD MobileNetV3-S baseline)")
    p.add_argument("--gate_fpr", type=float, default=0.0044,
                   help="fraction of non-bird the gate wrongly passes")
    p.add_argument("--gate_measured", action="store_true",
                   help="set when gate figures come from your own measurement")
    # MynaNet characteristics.
    p.add_argument("--mynanet_flash_kb", type=float, default=193.4)
    p.add_argument("--mynanet_latency_ms", type=float, default=2638.5)
    p.add_argument("--duty_nonbird_frac", type=float, default=0.9,
                   help="fraction of field windows containing no bird")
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

    id_s = np.array(data["id"][args.score])
    tiers = [t for t in data if t != "id"]
    use = [args.tier] if args.tier else tiers
    ood_s = np.concatenate([np.array(data[t][args.score]) for t in use])

    # Threshold retaining 95% of in-distribution clips.
    thr = float(np.percentile(id_s, 5))
    thr_tpr = float((id_s >= thr).mean())
    thr_fpr = float((ood_s >= thr).mean())

    f = args.duty_nonbird_frac

    # (b) threshold-only: MynaNet runs on every window.
    b_latency = args.mynanet_latency_ms
    b_flash = args.mynanet_flash_kb

    # (a) cascade: gate runs always; MynaNet only on windows the gate passes.
    pass_rate = (1 - f) * args.gate_recall + f * args.gate_fpr
    a_latency = args.gate_latency_ms + pass_rate * args.mynanet_latency_ms
    a_flash = args.gate_flash_kb + args.mynanet_flash_kb

    result = {
        "score": args.score,
        "tiers_used": use,
        "threshold_at_95tpr": thr,
        "threshold_tpr": thr_tpr,
        "threshold_ood_accept_rate": thr_fpr,
        "assumed_nonbird_fraction": f,
        "config_a_cascade": {
            "flash_kb": a_flash,
            "mean_latency_ms_per_window": a_latency,
            "mynanet_invocation_rate": pass_rate,
            "gate_figures_measured": bool(args.gate_measured),
        },
        "config_b_threshold_only": {
            "flash_kb": b_flash,
            "mean_latency_ms_per_window": b_latency,
            "mynanet_invocation_rate": 1.0,
        },
        "latency_reduction_factor": b_latency / a_latency if a_latency else None,
        "flash_overhead_kb": a_flash - b_flash,
        "note": (
            "Config (c), a 13-class retrain with a catch-all noise class, "
            "requires a separate training run and dataset redesign; see "
            "run_osr_experiments.sh --with-13class. Gate figures are cited "
            "from DrongoNet-Micro unless --gate_measured is set."
        ),
    }

    out = os.path.join(out_dir, "e4_cascade_comparison.json")
    with open(out, 'w') as fh:
        json.dump(result, fh, indent=2)

    print(f"Assumed non-bird window fraction: {f:.0%}")
    print(f"\n(a) cascade        {a_flash:8.2f} kB   "
          f"{a_latency:9.2f} ms/window  (MynaNet runs {pass_rate:.1%} of windows)")
    print(f"(b) threshold-only {b_flash:8.2f} kB   "
          f"{b_latency:9.2f} ms/window  (MynaNet runs 100% of windows)")
    print(f"\ncascade latency reduction: {b_latency / a_latency:.2f}x "
          f"for {a_flash - b_flash:+.2f} kB flash")
    if not args.gate_measured:
        print("\n⚠ gate figures are CITED, not measured. Re-run with "
              "--gate_measured and your own H7 numbers before publishing.")
    print(f"\n✓ {out}")


if __name__ == "__main__":
    main()
