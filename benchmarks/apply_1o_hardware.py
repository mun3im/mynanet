#!/usr/bin/env python3
"""
apply_1o_hardware.py — swap the 1j hardware proxy for 1o's real measurements.

Context
-------
Every on-device compute figure currently in the thesis and the arXiv paper was
measured on model 1j and reused as a proxy, because 1o had never been flashed.
Those figures are marked \\textcolor{red}{...} in the paper and footnoted in the
thesis. When 1o is measured, several *derived* quantities move with the primary
ones — battery life, average current, duty cycle, timing margin, energy ratios —
and getting one of them out of step is exactly how the earlier three-vintage
accuracy mess started. This script recomputes all of them from the four primary
measurements and prints an exact, file-by-file replacement list.

It does not edit anything by default. Use --write only after reviewing --report.

Usage
-----
    # See what the current (1j proxy) values imply, and where they live:
    python3 apply_1o_hardware.py --report

    # Recompute everything for 1o's measurements:
    python3 apply_1o_hardware.py --latency 1450 --power 390 --arena 620 \\
                                 --arena-alloc 1024 --report

    # Same, but also rewrite the .tex files in place (backs up first):
    python3 apply_1o_hardware.py --latency 1450 --power 390 --arena 620 \\
                                 --arena-alloc 1024 --write

Primary measurements to supply
------------------------------
    --latency      classifier inference, ms   (1j proxy: 2638.5)
    --power        instantaneous draw, mW     (1j proxy: 402.7)
    --arena        tensor arena used, kB      (1j proxy: 1225)
    --arena-alloc  arena allocated, kB        (1j proxy: 1500)

Everything else is derived.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

THESIS = Path.home() / "Dropbox/Thesis"
PAPER = Path.home() / "Dropbox/Paper4_MynaNet_TECS/mynanet_arxiv.tex"

# ---- fixed model / platform constants (do not change without re-deriving) ----
T_CYCLE = 3000.0        # ms, analysis window
MEL_M7 = 27.5           # ms, classifier-side mel preprocessing (measured)
GATE_M7 = 47.0          # ms, gate on M7 (mel 27.5 + Micro 19.4), measured
GATE_M4 = 84.75         # ms, gate MEASURED on M4 (mel 54.49 + Micro 30.26), mean of 10 runs
I_M4, I_M7_ACTIVE, I_M7_SLEEP = 20.0, 80.0, 3.0     # mA, datasheet
P_GATE_MW, P_QUIESCENT_MW = 78.0, 75.9              # mW, MEASURED (INA219) — gate costs 2.1 mW over idle
ETA, C_BATT = 0.85, 10000.0                          # regulator eff., mAh
F_ACT, RECALL, PRECISION = 0.075, 0.977, 0.81        # representative operating point
SRAM_LARGEST_CONTIGUOUS = 512.0   # kB, AXI SRAM in D1 — the arena must beat this
PROJ_LATENCY, PROJ_ENERGY = 51.0, 6.0                # ms, mJ — original MAC-proportional projection

PROXY = dict(latency=2638.5, power=402.7, arena=1225.0, arena_alloc=1500.0)


def derive(latency: float, power: float, arena: float, arena_alloc: float) -> dict:
    d = {}
    latency_ms, power_mw, arena_kb, arena_alloc_kb = latency, power, arena, arena_alloc
    d["latency"] = latency_ms
    d["power"] = power_mw
    d["arena"] = arena_kb
    d["arena_alloc"] = arena_alloc_kb

    d["energy_j"] = power_mw * 1e-3 * latency_ms * 1e-3          # J per inference
    d["classifier_window"] = MEL_M7 + latency_ms                  # ms
    d["hit_rate"] = F_ACT * RECALL / PRECISION

    duty = d["classifier_window"] / T_CYCLE
    hd = d["hit_rate"] * duty
    d["avg_current"] = I_M4 + hd * I_M7_ACTIVE + (1 - hd) * I_M7_SLEEP
    d["battery_days"] = ETA * C_BATT / d["avg_current"] / 24

    d["chain_worst"] = GATE_M4 + d["classifier_window"]
    d["margin"] = T_CYCLE - d["chain_worst"]
    d["feasible"] = d["margin"] > 0

    d["m4_frac"] = GATE_M4 / T_CYCLE
    d["m7_frac"] = d["hit_rate"] * d["classifier_window"] / T_CYCLE
    d["quiescent_frac"] = 1 - d["m4_frac"] - d["m7_frac"]

    d["latency_ratio"] = latency_ms / PROJ_LATENCY
    d["energy_ratio"] = (d["energy_j"] * 1e3) / PROJ_ENERGY
    d["power_ratio"] = power_mw / (PROJ_ENERGY / PROJ_LATENCY * 1e3)
    d["mw_at_1_per_min"] = d["energy_j"] / 60 * 1e3

    d["fits_internal"] = arena_kb <= SRAM_LARGEST_CONTIGUOUS
    return d


def fmt_report(d: dict, label: str) -> str:
    L = [f"\n{'='*72}\n{label}\n{'='*72}"]
    L.append("PRIMARY (measured)")
    L.append(f"  classifier inference     {d['latency']:>10.1f} ms")
    L.append(f"  instantaneous power      {d['power']:>10.1f} mW")
    L.append(f"  tensor arena used        {d['arena']:>10.1f} kB  of {d['arena_alloc']:.0f} kB allocated")
    L.append(f"  arena fits internal SRAM {'YES — expect a large latency drop' if d['fits_internal'] else 'NO — external SDRAM, bandwidth-bound':>10}")
    L.append("\nDERIVED")
    L.append(f"  energy / inference       {d['energy_j']:>10.3f} J   ({d['energy_j']*1e3:.1f} mJ)")
    L.append(f"  classifier window        {d['classifier_window']:>10.1f} ms  (mel {MEL_M7} + inference)")
    L.append(f"  hit rate h = fR/P        {d['hit_rate']*100:>10.2f} %")
    L.append(f"  average system current   {d['avg_current']:>10.2f} mA")
    L.append(f"  battery life (10 Ah)     {d['battery_days']:>10.1f} days")
    L.append(f"  worst-case chain         {d['chain_worst']:>10.1f} ms  (gate {GATE_M4} + classifier)")
    L.append(f"  timing margin            {d['margin']:>10.1f} ms  -> {'FEASIBLE' if d['feasible'] else '*** OVERRUN ***'}")
    L.append(f"  wall-clock quiescent     {d['quiescent_frac']*100:>10.1f} %   (M4 {d['m4_frac']*100:.1f}%, M7 {d['m7_frac']*100:.1f}%)")
    L.append(f"  vs MAC projection        {d['latency_ratio']:>10.0f}x latency, {d['energy_ratio']:.0f}x energy, {d['power_ratio']:.1f}x power")
    L.append(f"  avg draw @1 detection/min{d['mw_at_1_per_min']:>10.1f} mW")
    return "\n".join(L)


def replacements(old: dict, new: dict) -> list:
    """(description, old_string, new_string) triples for literal .tex substitution."""
    def th(x, dp=1):
        """Thesis number format: 2{,}638.5"""
        s = f"{x:,.{dp}f}"
        return s.replace(",", "{,}")

    r = []
    r.append(("classifier inference (thesis)",
              f"{th(old['latency'])}~ms", f"{th(new['latency'])}~ms"))
    r.append(("classifier window (thesis)",
              f"{th(old['classifier_window'],0)}~ms", f"{th(new['classifier_window'],0)}~ms"))
    r.append(("tensor arena (thesis)",
              f"{th(old['arena'],0)}~kB", f"{th(new['arena'],0)}~kB"))
    r.append(("arena allocated (thesis)",
              f"{th(old['arena_alloc'],0)}~kB", f"{th(new['arena_alloc'],0)}~kB"))
    r.append(("worst-case chain (thesis)",
              f"{th(old['chain_worst'],0)}~ms", f"{th(new['chain_worst'],0)}~ms"))
    r.append(("timing margin (thesis)",
              f"{old['margin']:.0f}~ms", f"{new['margin']:.0f}~ms"))
    r.append(("average current (thesis)",
              f"{old['avg_current']:.1f}~mA", f"{new['avg_current']:.1f}~mA"))
    r.append(("battery days (thesis, tilde)",
              f"{old['battery_days']:.0f}~days", f"{new['battery_days']:.0f}~days"))
    r.append(("battery days (thesis, prose)",
              f"{old['battery_days']:.0f} days", f"{new['battery_days']:.0f} days"))
    # paper forms
    r.append(("latency (paper SI)",
              f"\\SI{{{old['latency']:.1f}}}{{ms}}", f"\\SI{{{new['latency']:.1f}}}{{ms}}"))
    r.append(("latency (paper plain)",
              f"{old['latency']:.1f}~ms", f"{new['latency']:.1f}~ms"))
    r.append(("power (paper SI)",
              f"\\SI{{{old['power']:.1f}}}{{mW}}", f"\\SI{{{new['power']:.1f}}}{{mW}}"))
    r.append(("power (paper plain)",
              f"{old['power']:.1f}~mW", f"{new['power']:.1f}~mW"))
    r.append(("energy (paper SI)",
              f"\\SI{{{old['energy_j']:.2f}}}{{J}}", f"\\SI{{{new['energy_j']:.2f}}}{{J}}"))
    r.append(("energy (paper plain)",
              f"{old['energy_j']:.2f}~J", f"{new['energy_j']:.2f}~J"))
    r.append(("arena (paper)",
              f"{old['arena']:.0f}~KB", f"{new['arena']:.0f}~KB"))
    r.append(("arena (paper SI)",
              f"\\SI{{{old['arena']:.0f}}}{{KB}}", f"\\SI{{{new['arena']:.0f}}}{{KB}}"))
    return [(d, o, n) for d, o, n in r if o != n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latency", type=float, help="1o classifier inference, ms")
    ap.add_argument("--power", type=float, help="1o instantaneous power, mW")
    ap.add_argument("--arena", type=float, help="1o tensor arena used, kB")
    ap.add_argument("--arena-alloc", type=float, help="1o arena allocated, kB")
    ap.add_argument("--report", action="store_true", help="print analysis only")
    ap.add_argument("--write", action="store_true", help="apply replacements to .tex files")
    args = ap.parse_args()

    old = derive(**PROXY)
    print(fmt_report(old, "CURRENT — model 1j, used as proxy for 1o"))

    if not any([args.latency, args.power, args.arena, args.arena_alloc]):
        print("\nNo 1o measurements supplied. Re-run with --latency/--power/--arena/--arena-alloc.")
        print("\nFiles carrying these figures:")
        print(f"  thesis : {THESIS}/chap3-meth.tex, chap4-result.tex, chap5-disc.tex,")
        print(f"           frontmatter/abstract.tex")
        print(f"  paper  : {PAPER}")
        return

    new_vals = dict(
        latency=args.latency if args.latency else PROXY["latency"],
        power=args.power if args.power else PROXY["power"],
        arena=args.arena if args.arena else PROXY["arena"],
        arena_alloc=args.arena_alloc if args.arena_alloc else PROXY["arena_alloc"],
    )
    new = derive(**new_vals)
    print(fmt_report(new, "NEW — model 1o, measured"))

    print(f"\n{'='*72}\nCHANGE SUMMARY\n{'='*72}")
    for k, unit, dp in [("latency", "ms", 1), ("energy_j", "J", 3),
                        ("avg_current", "mA", 2), ("battery_days", "days", 1),
                        ("margin", "ms", 0), ("quiescent_frac", "", 3)]:
        print(f"  {k:<16} {old[k]:>10.{dp}f} -> {new[k]:>10.{dp}f} {unit}")
    if new["fits_internal"] and not old["fits_internal"]:
        print("\n  *** The arena now fits internal SRAM. The 'flash fit does not imply")
        print("      SRAM fit' narrative in thesis Sec. res_arena and Ch.5 must be")
        print("      REWRITTEN, not just renumbered — the finding changes character")
        print("      from a measured limitation to a design target that was met. ***")
    if not new["feasible"]:
        print("\n  *** TIMING OVERRUN: classifier exceeds the 3 s cycle. The cascade is")
        print("      no longer real-time feasible at this latency. ***")

    reps = replacements(old, new)
    print(f"\n{'='*72}\nLITERAL REPLACEMENTS ({len(reps)})\n{'='*72}")
    for desc, o, n in reps:
        print(f"  {desc:<32} {o!r} -> {n!r}")

    if not args.write:
        print("\n(dry run — pass --write to apply)")
        return

    targets = [THESIS / f for f in ("chap3-meth.tex", "chap4-result.tex",
                                    "chap5-disc.tex", "frontmatter/abstract.tex")]
    targets.append(PAPER)
    total = 0
    for path in targets:
        if not path.exists():
            print(f"  SKIP (missing): {path}")
            continue
        shutil.copy(path, str(path) + ".bak")
        s = path.read_text()
        n_file = 0
        for _, o, nw in reps:
            n_file += s.count(o)
            s = s.replace(o, nw)
        path.write_text(s)
        total += n_file
        print(f"  {path.name:<24} {n_file:>3} replacements (backup: {path.name}.bak)")
    print(f"\nTotal: {total}. Now rebuild both documents and re-read the prose around")
    print("each change — ratios stated in words (e.g. '52x slower') are NOT auto-updated.")


if __name__ == "__main__":
    main()
