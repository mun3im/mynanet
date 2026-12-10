# MynaNet open-set / OOD study (E1–E4)

Run these on the Linux/CUDA box. Everything here is host-side — none of it
touches the Portenta H7, so it can run in parallel with the 1o hardware
characterisation (R3) without contention beyond the GPU.

**Written 2026-08-14. Status: seed 42 retrained and verified on the Linux/CUDA
box (94.72% INT8, FP32→INT8 drop 0.00%, within the 94.56±0.58 band) — 4
seeds remain. E1–E4 not yet run.**

**Bug found and fixed 2026-08-14, same day, after the seed-42 run:**
`1o_fcn_epilogue.py` has no `--output_dir` flag — it always writes its
`results_mygardenbird_1_linux/<run>/` output relative to the process's CWD,
not relative to itself. `run_osr_retrain.sh` didn't `cd` anywhere first, so
when launched from `osr/`, seed 42's output silently landed in
`osr/results_mygardenbird_1_linux/...` instead of the canonical
`mynanet/results_mygardenbird_1_linux/...` where every other 1o run
(including the pruned originals this study exists to refill) actually lives.
Caught by checking the filesystem directly rather than trusting the script's
own success banner — the training itself was fine throughout, only the
output location was wrong. Artifacts moved into place by hand; both
`run_osr_retrain.sh` (now `cd`s to the mynanet root first) and
`run_osr_experiments.sh` (default `RESULTS_ROOT` was pointing at
`develop/results_mygardenbird_1_linux`, which holds zero `1o_*` runs) are
fixed so this can't recur on the remaining 4 seeds.

---

## What these experiments answer

The paper currently evaluates MynaNet closed-set: all 12 classes known, all
present at test time. A deployed biologger sees mostly *other* things —
other birds, wind, rain, traffic. A softmax classifier assigns every one of
those to a top-1 species, often confidently. §7 sells field deployability;
the evaluation doesn't yet support that. These four experiments close the
gap.

| | Question | Cost | Needs |
|---|---|---|---|
| **E1** | Can 1o reject unknowns using only its existing output? | ~1 h | retrained artifacts |
| **E2** | Does INT8 cost open-set capability that accuracy hides? | ~2 h | E1 + `.tflite` |
| **E3** | What threshold should a field node use? | seconds | E1 scores |
| **E4** | Is the DrongoNet cascade actually better than a threshold? | seconds | E1 scores |

**E2 is the novel one.** Closed-set argmax needs only the *ordering* of the
output vector; OOD scoring needs its *magnitudes*, which INT8 compresses. 1o
is reported quantisation-lossless at −0.03 pp closed-set — if open-set AUROC
drops materially under the same quantisation, that is a finding no
accuracy-only evaluation could surface, and it is specifically an
embedded-systems result. That is the piece TECS reviewers will value most.

---

## Step 0 — Prerequisite: regenerate model artifacts

**This is required and non-obvious.** The canonical 1o result directories
were pruned of weights after training. Only seed 7 still has a
`model_int8.tflite`; **none** retain `model_fp32.keras`. E1 needs the FP32
model (logits + penultimate embeddings) and E2 needs both.

```bash
cd ~/Dropbox/Conda/mynanet/osr
bash run_osr_retrain.sh 42          # single seed first, as a smoke test
```

Retrains 1o under the identical config and seed, so it must reproduce the
published accuracy. **Check this before going further:**

- expect INT8 ≈ **94.56 % ± 0.58** (seed 42 alone will land somewhere in band)
- if it doesn't reproduce, **stop** — something in the pipeline has drifted,
  and every OSR number built on it would be unsound

Then the rest:

```bash
bash run_osr_retrain.sh             # all 5 canonical seeds (42 100 786 7 2020)
```

Note seed **2024 is withdrawn** and is not in the list, per the canonical
seed-set rule in the project CLAUDE.md.

---

## Step 1 — Assemble the OOD tiers

> **Paths:** both the Mac and the Linux box mount the corpus at
> `/Volumes/Evo/` (confirmed 2026-08-14), so the script defaults for
> `FLAT_DIR`, `SPLITS_CSV` and `OOD_SPECIES_DIR` are already correct on
> both — no overriding needed. Only the two paths below that have no
> default (`OOD_NONBIRD_DIR`, `OOD_BREADTH_DIR`) must be set.

Three tiers, deliberately separated. Do **not** pool them into one AUROC —
tier 1 is near-trivial and tier 2/3 are where the system actually fails;
pooling hides that.

### tier 1 — non-bird environmental (SEABAD negatives)

25,000 curated non-bird 3 s @ 16 kHz clips. Already the right format.

```bash
export OOD_NONBIRD_DIR=/path/to/seabad/negatives   # flat dir of .wav
```

A subsample of ~1,200 is plenty (`--limit_nonbird`, default 1200).

### tier 2 — unknown species (MyGardenBird-Plus)

Common Myna + Zebra Dove, 600 clips each, **same curation pipeline and same
Xeno-canto provenance as the core 12**. That provenance match is what makes
this tier trustworthy (see the confound warning below).

```bash
export OOD_SPECIES_DIR=/Volumes/Evo/MYGARDENBIRD/mygardenbirdplus16khz
```

⚠️ Point this at a directory containing **only** the two addendum species.
If you followed the Plus README's "Option A" merge into the 14-species
folder, your unknown set would contain the 12 knowns and every number would
be meaningless. Make a two-species directory instead.

### tier 3 — unknown-species breadth (the 27-species pool)

Optional, pending your intern. Low per-species counts are fine here —
20–50 clips/species is enough, because you're only *scoring* these, never
training on them. What you're buying is **species count**: per-species
rejection rates across 25+ unknowns is a distribution you can plot, versus
a single fragile number from two species.

```bash
export OOD_BREADTH_DIR=/path/to/27species   # class subdirs
```

Two things to check when the data arrives:
1. **16 kHz, 3 s clips?** If raw Xeno-canto, run them through the SEABAD
   `Stage3`/slicer pipeline first.
2. **Any overlap with the core 12 or the Plus 2?** Overlap contaminates the
   unknown set. Exclude before running.

---

## Step 2 — Run

```bash
cd ~/Dropbox/Conda/mynanet/osr
bash run_osr_experiments.sh 42       # one seed end-to-end first
bash run_osr_experiments.sh          # then all five
```

Per-seed outputs land in `<run_dir>/osr/`; the aggregate LaTeX lands in
`osr/osr_summary.tex`.

Individual scripts, if you want to iterate on one:

```bash
python3 e1_osr_posthoc.py  --run_dir DIR --flat_dir ... --splits_csv ... --ood_species_dir ...
python3 e2_quant_osr.py    --run_dir DIR ...
python3 e3_threshold_ops.py --run_dir DIR --score energy
python3 e4_cascade.py       --run_dir DIR --gate_measured --gate_latency_ms 0.9
```

E3 and E4 reuse E1's cached per-clip scores, so they re-run in seconds —
iterate freely on base rates and thresholds.

---

## Step 3 — Aggregate and drop into the paper

```bash
python3 aggregate_osr.py --results_root ../develop/results_mygardenbird_1_linux \
                         --seeds 42 100 786 7 2020
```

Writes `osr_summary.tex` (two ready tables, verified to compile with
`booktabs`) and `osr_summary.csv`. Missing seeds are **reported, not
silently averaged over** — consistent with the house rule that numbers are
regenerated from disk rather than hand-copied.

---

## ⚠️ The methodological trap — read before writing this up

Your OOD data comes from **different corpora** than MyGardenBird. SEABAD
negatives originate from ESC-50/FSC22/BirdVox/Warblr; MyGardenBird is
Xeno-canto. A model can appear to reject OOD superbly while actually
detecting *recording-channel* artifacts — codec, microphone, noise floor,
bandwidth — rather than semantic novelty. This is the classic failure mode
of cross-corpus OOD evaluation and a sharp reviewer will raise it.

Mitigations, strongest first:

1. **Lead with tier 2.** MyGardenBird-Plus is provenance-matched by
   construction, so the channel is controlled. Report tier 1 as the easy
   case, not the headline.
2. **Channel-confound control.** Train a small classifier to predict
   *corpus* from the clip. If corpus is trivially separable, say so
   explicitly and lean on tier 2/3 for the load-bearing claims.
3. **SNR check.** `clips.csv` has `snr_db`. Confirm OOD scores aren't merely
   tracking SNR — stratify tier-2 rejection by SNR tercile.

One disclosure to make rather than let a reviewer find: per its README, the
Plus pair was collected **without the regional provenance constraint**
applied to the core 12 (insufficient ASEAN/Indo-Malayan recordings). That's
a geographic asymmetry, not a channel one, and stating it reads as rigor.

---

## Where this goes in the paper

Modest and additive — no restructuring, ~+3–4 pages.

- **New §6.x "Open-set behaviour"** after §6.8 (LOSO): the two generated
  tables plus a threshold/operating-point figure from E3.
- **§3 `sec:problem`**: add an open-set bullet to the design constraints.
  The framing parallels your existing RAM bullet exactly — *closed-set
  accuracy alone does not establish field deployability*, just as *flash fit
  does not imply SRAM fit*. Reuse that structure; it's already load-bearing
  in the paper and reviewers responded to it.
- **§7 `sec:embedded`**: note that OSR scoring adds **zero flash and zero
  latency** (E1 changes only how the existing output vector is thresholded).
- **§9 Limitations**: replace the current one-sentence deferral with the
  measured result.
- **Abstract + contributions**: one clause each.

**Scope decision to make first:** the paper currently defers open-set to the
companion system paper (`zabidi2026portenta`). My read — **E2 belongs in
this paper** (it's a property of the quantised model, which is this paper's
subject), while the full cascade architecture (E4) fits more naturally in
the companion. E4 is included here anyway because it's nearly free once E1
has run, and it converts an asserted design claim into a measured one.

Unrelated but worth fixing in the same pass: `mynanet_arxiv.tex` ~line 853,
`fig:ablation_chain` caption still says "1j, MynaNet" — a leftover from
before the 1o promotion, already flagged in CLAUDE.md.

---

## Files

| File | Purpose |
|---|---|
| `osr_common.py` | Feature extraction (verbatim from 1o), model I/O, scoring rules, metrics |
| `e1_osr_posthoc.py` | E1 — post-hoc OSR, six scoring rules × three tiers |
| `e2_quant_osr.py` | E2 — FP32 vs INT8 open-set degradation |
| `e3_threshold_ops.py` | E3 — threshold sweep under realistic base rates |
| `e4_cascade.py` | E4 — cascade vs threshold-only, flash/latency |
| `aggregate_osr.py` | Cross-seed aggregation → LaTeX + CSV |
| `run_osr_retrain.sh` | Step 0 — regenerate pruned model artifacts |
| `run_osr_experiments.sh` | Master driver for E1–E4 across seeds |

### Two implementation notes

**Front-end drift.** `osr_common.compute_spec` is copied verbatim from
`develop/1o_fcn_epilogue.py`. If 1o's front-end ever changes, change it here
too — otherwise the model is fed features it was never trained on and every
score is invalid.

**Normalisation stats come from the train split only** — never from data
including the OOD clips, which would leak the OOD distribution into the
features and inflate rejection performance. Cached per run dir as
`osr_global_stats.json`.

**INT8 output is a probability vector, not logits.** 1o's converter applies
softmax before the int8 output, so energy and max-logit aren't computable
identically on both paths. E2 therefore compares **MSP and entropy only**,
which are defined on probabilities and directly comparable. Do not compare
an FP32 energy score against an INT8 pseudo-energy — that confounds the
quantisation effect with a change of scoring rule. State this asymmetry in
the paper.
