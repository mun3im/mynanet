#!/usr/bin/env python3
"""
extract_canonical.py — rebuild every results table straight from disk.

Why this exists
---------------
Three different values for MynaNet's INT8 accuracy were in circulation
(94.91, 95.06, 94.14) because per-seed numbers had been hand-copied into
`analyze_significance.py` and `e2_perseed_int8.csv` and then drifted from the
run directories they were transcribed from. The primary artifacts on disk never
disagreed with themselves. This script reads those artifacts and emits the
tables, so no hand-maintained copy is needed and the drift cannot recur.

`analyze_significance.py` and `e2_perseed_int8.csv` are superseded. Do not cite
them.

Canonical seed set: 42, 100, 786, 7, 2020.  Seed 2024 was withdrawn 2026-08-02
and is excluded from every aggregate.

Usage
-----
    python3 extract_canonical.py                 # all tables to stdout
    python3 extract_canonical.py --markdown      # markdown for RESULTS_CANONICAL.md
    python3 extract_canonical.py --latex         # LaTeX table bodies
    python3 extract_canonical.py --check         # warn on incomplete seed sets
"""
from __future__ import annotations

import argparse
import itertools
import random
import re
import statistics as st
from pathlib import Path

CANONICAL_SEEDS = [42, 100, 786, 7, 2020]
EXCLUDED_SEEDS = {2024}
REPO = Path(__file__).resolve().parent.parent
ABLATION_DIR = REPO / "results_mygardenbird_1_linux"
PEER_DIR = REPO / "benchmarks" / "results_mygardenbird_5_linux"
CEILING_DIR = REPO / "benchmarks" / "results_effnetb0_ceiling_linux"

ADOPTED = "1o"  # MynaNet, promoted from 1j on 2026-08-02

PATTERNS = {
    "fp32": re.compile(r"FP32 (?:\(\.keras\)|Accuracy):\s+([\d.]+)%"),
    "int8": re.compile(r"INT8 (?:TFLite )?Accuracy:\s+([\d.]+)%"),
    "params": re.compile(r"Total Parameters:\s+([\d,]+)"),
    "size": re.compile(r"INT8 \(\.tflite\)\s*:\s*([\d.]+) KB"),
}

DESCRIPTIONS = {
    "1a": "Standard 2D CNN baseline", "1b": "Depthwise-separable baseline",
    "1c": "DS + SE", "1d": "DS + residual only", "1e": "DS + SE + residual",
    "1f": "DS + SE + residual, widened", "1g": "+ Multi-head self-attention",
    "1i": "MBV2-style + SE", "1j": "MBV3-style 5x5 dw + SE",
    "1l": "MBV3 + hard-swish", "1m": "EfficientNet-style SE",
    "1o": "MBV3 + Matchbox epilogue  [MynaNet]",
    "5a": "MatchBoxNet 3x2x64", "5b": "DS-CNN-L (Hello Edge)",
    "5c": "BC-ResNet-8", "5d": "TC-ResNet-14",
}
MCU_INCOMPATIBLE = {"1g"}  # BATCH_MATMUL absent from TFLite Micro op set
TIER2_BUDGET_KB = 512.0    # models above this cannot be deployed regardless of ops

# Deliberately excluded from the ablation chain. Listed explicitly so that their
# absence is a recorded decision rather than something that looks like an
# oversight when someone browses the results directory.
EXCLUDED_MODELS = {
    "1k": "MBV3-SE v2, 499,972 params / 650.0 kB INT8 — 27% over the 512 kB "
          "Tier 2 budget, so not deployable on the target regardless of accuracy. "
          "Also never run in the canonical config (only warm50 and specaugment).",
    "1n": "EfficientNet-B0 at 224 mels — a vision ceiling reference, not a member "
          "of the MynaNet family. Duplicates results_effnetb0_ceiling_linux at "
          "non-canonical splits. Its own report self-labels as 'Model 1r'.",
}


def parse_report(path: Path) -> dict:
    text = path.read_text(errors="replace")
    out = {}
    for key, rx in PATTERNS.items():
        m = rx.search(text)
        if m:
            raw = m.group(1).replace(",", "")
            out[key] = int(raw) if key == "params" else float(raw)
    return out


def collect(root: Path, model_rx: str, require=("mixup0.2_split80:10:10",)) -> dict:
    """model_id -> {seed: metrics}. Canonical config only; excluded seeds dropped.

    `require` is a tuple of substrings that must ALL appear in the directory
    name. The mel-resolution token is load-bearing: the ablation directory also
    holds mels48/mels80 sweep runs which otherwise collide with the canonical
    mels64 run for the same model and seed, silently overwriting it.
    """
    found: dict = {}
    if not root.is_dir():
        return found
    for report in sorted(root.glob("*/training_report.txt")):
        # Two split-token conventions coexist on disk: `split80:10:10` (most
        # models) and `split80_10_10` (1a, 1b). Normalise before filtering, or
        # the underscore form is silently dropped and the ablation chain loses
        # its two baseline models.
        name = re.sub(r"split(\d+)_(\d+)_(\d+)", r"split\1:\2:\3", report.parent.name)
        if any(tok not in name for tok in require):
            continue
        m = re.match(model_rx, name)
        s = re.search(r"rand(\d+)", name)
        if not (m and s):
            continue
        seed = int(s.group(1))
        if seed in EXCLUDED_SEEDS:
            continue
        model = m.group(1)
        if model in EXCLUDED_MODELS:
            continue
        if seed in found.get(model, {}):
            raise SystemExit(
                f"Duplicate run for {model} seed {seed}: {name}\n"
                f"  `require` filter {require} is not selective enough."
            )
        found.setdefault(model, {})[seed] = parse_report(report)
    return found


def agg(per_seed: dict, key: str = "int8") -> tuple:
    vals = [per_seed[s][key] for s in CANONICAL_SEEDS
            if s in per_seed and key in per_seed[s]]
    if not vals:
        return None, None, 0
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return st.mean(vals), sd, len(vals)


def paired_stats(a: list, b: list, n_boot: int = 10000) -> tuple:
    """Paired mean difference, exact permutation p, bootstrap 95% CI."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    obs = abs(st.mean(d))
    p = sum(
        1 for signs in itertools.product([1, -1], repeat=n)
        if abs(st.mean([s * v for s, v in zip(signs, d)])) >= obs - 1e-12
    ) / 2 ** n
    rng = random.Random(0)
    means = sorted(st.mean([rng.choice(d) for _ in d]) for _ in range(n_boot))
    return st.mean(d), p, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def seeds_of(per_seed: dict, key: str = "int8") -> list:
    return [per_seed[s][key] for s in CANONICAL_SEEDS
            if s in per_seed and key in per_seed[s]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    ablation = collect(ABLATION_DIR, r"(1[a-z])_",
                       require=("mels64", "mixup0.2_split80:10:10"))
    peers = collect(PEER_DIR, r"(5[a-d])_",
                    require=("mixup0.2_split80:10:10",))
    ceiling = collect(CEILING_DIR, r"(effnetb0)_",
                      require=("mels224", "mixup0.2"))

    if args.check:
        print(f"Canonical seeds: {CANONICAL_SEEDS}   excluded: {sorted(EXCLUDED_SEEDS)}\n")
        incomplete = False
        for label, group in (("ablation", ablation), ("peer", peers), ("ceiling", ceiling)):
            for model, per_seed in sorted(group.items()):
                missing = [s for s in CANONICAL_SEEDS if s not in per_seed]
                if missing:
                    incomplete = True
                    print(f"  INCOMPLETE  {label:9s} {model:10s} missing seeds {missing}")
        print("\nAll included models complete at n=5." if not incomplete
              else "\nRun benchmarks/run_fill_gaps.sh to close these gaps.")
        if EXCLUDED_MODELS:
            print("\nDeliberately excluded from the ablation chain:")
            for model, why in sorted(EXCLUDED_MODELS.items()):
                print(f"  {model}: {why}")
        return

    if ADOPTED not in ablation:
        raise SystemExit(f"Adopted model {ADOPTED} not found under {ABLATION_DIR}")
    myna = seeds_of(ablation[ADOPTED])
    m_mean, m_sd, m_n = agg(ablation[ADOPTED])

    print(f"\n{'='*74}\nMynaNet = model {ADOPTED}   INT8 {m_mean:.2f} +/- {m_sd:.2f}  (n={m_n})\n{'='*74}")

    # ---- ablation ----------------------------------------------------------
    print("\nABLATION (canonical config, ranked by INT8)\n")
    if args.markdown:
        print("| Model | Description | Params | kB | INT8 acc. | MCU |")
        print("|---|---|---:|---:|---|:--:|")
    ranked = sorted(
        ((k, v) for k, v in ablation.items() if agg(v)[2] == len(CANONICAL_SEEDS)),
        key=lambda kv: -agg(kv[1])[0],
    )
    for model, per_seed in ranked:
        mean, sd, n = agg(per_seed)
        any_run = next(iter(per_seed.values()))
        params = any_run.get("params", 0)
        size = any_run.get("size", 0.0)
        over_budget = size > TIER2_BUDGET_KB
        mcu = "x" if (model in MCU_INCOMPATIBLE or over_budget) else "y"
        desc = DESCRIPTIONS.get(model, "")
        if args.markdown:
            print(f"| {model} | {desc} | {params:,} | {size:.1f} | {mean:.2f} ± {sd:.2f}% | {mcu} |")
        elif args.latex:
            row = (f"{model} & {desc} & {params:,} & {size:.1f} & "
                   f"{mean:.2f} $\\pm$ {sd:.2f}\\% & "
                   f"{'$\\times$' if mcu == 'x' else '\\checkmark'} \\\\")
            print(row.replace(",", "{,}"))
        else:
            print(f"  {model:4s} {mean:6.2f} ± {sd:4.2f}  {params:>8,}  {size:>7.1f} kB  {desc}")

    # ---- peers -------------------------------------------------------------
    if peers:
        print("\n\nPEER ARCHITECTURES vs MynaNet (paired, n=5)\n")
        if args.markdown:
            print("| Architecture | Params | kB | INT8 acc. | Delta | 95% CI | p |")
            print("|---|---:|---:|---|---:|---|---:|")
        for model, per_seed in sorted(peers.items(), key=lambda kv: -agg(kv[1])[0]):
            mean, sd, n = agg(per_seed)
            vals = seeds_of(per_seed)
            any_run = next(iter(per_seed.values()))
            if len(vals) != len(myna):
                print(f"  {model}: seed mismatch ({len(vals)} vs {len(myna)}), skipping test")
                continue
            delta, p, lo, hi = paired_stats(myna, vals)
            desc = DESCRIPTIONS.get(model, model)
            if args.markdown:
                print(f"| {desc} | {any_run.get('params',0):,} | {any_run.get('size',0):.1f} | "
                      f"{mean:.2f} ± {sd:.2f}% | +{delta:.2f} | ({lo:+.2f}, {hi:+.2f}) | {p:.3f} |")
            else:
                print(f"  {desc:26s} {mean:6.2f} ± {sd:4.2f}   D{delta:+6.2f}  "
                      f"CI({lo:+.2f},{hi:+.2f})  p={p:.3f}")
        print(f"\n  Minimum attainable two-sided p at n={len(myna)}: "
              f"{2/2**len(myna):.4f} — a clean sweep, not a near-miss.")

    # ---- ceiling -----------------------------------------------------------
    if ceiling:
        print("\n\nEFFICIENTNET-B0 CEILING (quantisation collapse)\n")
        for model, per_seed in ceiling.items():
            fp_mean, fp_sd, fp_n = agg(per_seed, "fp32")
            i8_mean, i8_sd, i8_n = agg(per_seed, "int8")
            any_run = next(iter(per_seed.values()))
            if fp_mean and i8_mean:
                print(f"  FP32 {fp_mean:.2f} ± {fp_sd:.2f}  (n={fp_n})")
                print(f"  INT8 {i8_mean:.2f} ± {i8_sd:.2f}  (n={i8_n})")
                print(f"  quantisation loss: {fp_mean - i8_mean:+.2f} pp")
                print(f"  params {any_run.get('params',0):,}   INT8 {any_run.get('size',0):.1f} kB")
                print(f"  MynaNet advantage in INT8: {m_mean - i8_mean:+.2f} pp")
                if i8_n < len(CANONICAL_SEEDS):
                    print(f"  NOTE: only n={i8_n}; run `bash run_fill_gaps.sh A` to reach n=5.")
    print()


if __name__ == "__main__":
    main()
