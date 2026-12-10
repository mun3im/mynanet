#!/usr/bin/env python3
"""Aggregate E5 end-to-end cascade results across seeds -> CSV + console table."""
import glob
import json
import os
import statistics as st

PAT = os.path.expanduser(
    "~/Dropbox/Conda/mynanet/results_mygardenbird_1_linux/"
    "1o_mbv3_matchbox_mels64_*_split80:10:10_linux/osr/e5_cascade_endtoend.json"
)


def ms(v):
    if not v:
        return "--"
    if len(v) == 1:
        return "%.2f" % v[0]
    return "%.2f ± %.2f" % (st.mean(v), st.stdev(v))


def main():
    files = sorted(glob.glob(PAT))
    if not files:
        print("no E5 results found")
        return
    rows = [json.load(open(f)) for f in files]
    k = [r["known"] for r in rows if "known" in r]

    alone = [x["mynanet_alone_accuracy"] * 100 for x in k]
    gate = [x["gate_pass_rate_recall"] * 100 for x in k]
    casc = [x["cascade_endtoend_accuracy"] * 100 for x in k]
    surv = [x["accuracy_on_gate_survivors"] * 100 for x in k]
    lost = [x["accuracy_lost_to_gate_pp"] for x in k]

    print("\n=== E5 end-to-end cascade, n=%d seeds ===\n" % len(k))
    print("KNOWN (MyGardenBird test, 12 species)")
    print("  MynaNet alone, closed-set acc      : %s %%" % ms(alone))
    print("  DrongoNet gate pass rate (recall)  : %s %%" % ms(gate))
    print("  Accuracy on gate survivors         : %s %%" % ms(surv))
    print("  CASCADE end-to-end accuracy        : %s %%" % ms(casc))
    print("  Accuracy lost to the gate          : %s pp" % ms(lost))

    for key, label in (("ood1_nonbird", "OOD-1 non-bird (SEABAD negatives)"),
                       ("ood2_unknown_species", "OOD-2 unknown BIRD species")):
        vals = [r[key] for r in rows if key in r]
        if not vals:
            continue
        fr = [v["cascade_false_species_rate"] * 100 for v in vals]
        rj = [v["gate_rejection_rate"] * 100 for v in vals]
        print("\n%s  (n=%d clips)" % (label, vals[0]["n"]))
        print("  MynaNet alone false-species rate   : 100.00 %  (no reject path)")
        print("  CASCADE false-species rate         : %s %%" % ms(fr))
        print("  Gate rejection rate                : %s %%" % ms(rj))

    dest = os.path.expanduser("~/Dropbox/Conda/mynanet/osr/e5_summary.csv")
    with open(dest, "w") as fh:
        fh.write("metric,mean,sd,n\n")
        def w(nm, v):
            fh.write("%s,%.4f,%.4f,%d\n" % (
                nm, st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)))
        w("known_mynanet_alone_acc_pct", alone)
        w("known_gate_pass_rate_pct", gate)
        w("known_cascade_endtoend_acc_pct", casc)
        w("known_acc_on_survivors_pct", surv)
        w("known_acc_lost_to_gate_pp", lost)
        for key in ("ood1_nonbird", "ood2_unknown_species"):
            vals = [r[key] for r in rows if key in r]
            if vals:
                w(key + "_cascade_false_species_pct",
                  [v["cascade_false_species_rate"] * 100 for v in vals])
                w(key + "_gate_rejection_pct",
                  [v["gate_rejection_rate"] * 100 for v in vals])
    print("\nwrote", dest)


if __name__ == "__main__":
    main()
