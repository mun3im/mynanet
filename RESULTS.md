## 🔒 MobileNetV2 width sweep — v2.0 15sp, ImageNet-pretrained (completed 2026-12-05)

Control for the MBv3 INT8 collapse. Same recipe as the MBv3 sweep (64x184, lr 3e-3, CPU, full-integer PTQ, site-grouped 80:10:10).
Script `benchmarks/e3b_mobilenetv2_width_sweep.py`; results `benchmarks/logs_15sp_gapfill/results_e3b_mbv2_width_15sp/`.

| Width | Size (KB) | 42 | 100 | 786 | 7 | 2020 | FP32 mean±sd | INT8 mean±sd |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 965.2 | 78.52/77.71 | 83.14/83.03 | 77.94/77.48 | 83.49/83.72 | 82.33/83.14 | 81.08±2.65 | 81.02±3.13 |
| 0.75 | 1720.0 | 87.30/87.53 | 87.99/87.30 | 86.37/86.61 | 89.03/89.61 | 86.84/87.76 | 87.51±1.04 | 87.76±1.12 |
| 1.0 | 2662.9 | 88.91/89.15 | 86.72/86.37 | 87.41/86.95 | 88.91/89.03 | 90.18/90.18 | 88.43±1.37 | 88.34±1.61 |

(cells = FP32/INT8 %). V2 loses <0.1pp under PTQ vs V3's 28-36pp collapse → the drop is V3-specific (hard-swish/SE), not a pipeline bug. Folded into `tab:mobilenet_baseline` + `sec:mobilenet`.

## 🔒 1o LOSO — v2.0 15sp (completed 2026-12-05)

5-fold leave-one-source-out, seed 42, mixup 0.2, 64 mels, 64x184, GPU (`develop/run_loso_1o_15sp_gpu_queue.sh`).
Folds from `/Volumes/Evo/MYGARDENBIRD_v2_fresh/.../loso_splits/` (8655 clips, 1739 sources).

| Fold | FP32 | INT8 | Test n |
|---|---|---|---|
| 0 | 94.23 | 94.47 | 1663 |
| 1 | 93.80 | 93.68 | 1789 |
| 2 | 90.00 | 89.78 | 1780 |
| 3 | 91.82 | 91.82 | 1736 |
| 4 | 89.51 | 89.27 | 1687 |
| **Mean ± sd** | **91.87 ± 2.14** | **91.80 ± 2.30** | 8655 |

Δ vs fixed-split 5-seed INT8 (92.77 ± 0.71): −0.97 pp. Folded into `sec:loso`/`tab:loso` (1q-16mel LOSO column dropped — not rerun on 15sp). Supersedes the 12-class 1o LOSO (94.32/94.36).

## 🔒 1o split-ratio × augmentation — v2.0 15sp (completed 2026-12-05)

Seed 42, single run per cell, GPU (`develop/run_1o_splitratio_gpu_queue.sh`). FP32 / INT8 %.

| Split | Test n | Mixup 0.2 | SpecAugment |
|---|---|---|---|
| 80:10:10 | 866 | 91.45 / 92.15 | 92.49 / 92.38 |
| 75:10:15 | 1298 | 92.68 / 92.76 | 91.14 / 91.06 |
| 70:15:15 | 1299 | 92.07 / 91.99 | 91.84 / 91.76 |
| Mean INT8 | | 92.30 | 91.73 |

Mixup +0.57 pp on average (only the 75:10:15 gap exceeds seed sd 0.71). Split ratio has no material effect. Supersedes 1j's 12-class single-seed ablation. Folded into `tab:training_ablation`.
Note: the 80:10:10 seed-42 mixup/specaugment result dirs were overwritten by these runs (same dir names as the earlier hparam ablation).

# MynaNet — Results & Reference Archive

This file holds completed experiment results, locked numbers, and historical
reference tables. For outstanding/pending work, see `CLAUDE.md`.

> ⚠️ **STALE-DATA CAVEAT (as of 2026-08-30):** The "CURRENT STRONGEST MODELS"
> section below (2026-08-27 campaign) is the up-to-date ranking. The
> "LOCKED MODEL HIGHLIGHTS" section further down is **superseded** for the
> "what's the best model" question — its numbers use a *different* input
> configuration (64×300 mel frames) that is not directly comparable to the
> 64×184 numbers in the current table. Kept for its own historical record.

---
# 🔒 1a-1o ABLATION CHAIN — v2.0 15-SPECIES, SITE-GROUPED SPLIT (locked 2026-11-25)
---

Full ablation chain, `mygardenbird16khz` v2.0 dataset (15 species,
site-grouped 80:10:10 split, `MYGARDENBIRD_v2_fresh`), 5 random seeds each
(42/100/786/7/2020) unless noted. H7 flash/arena figures are from real
Portenta H7 hardware (`arduino:mbed_portenta:envie_m7`, `/dev/ttyACM0`),
fixed op resolver kept identical across stages except where noted.

**Promoted candidate: 1o** (MBv3-matchbox / FCN epilogue) — chosen over
1l despite 1l's higher mean accuracy (93.23% vs 92.77%, within ~1 sd)
because 1o uses less flash budget (34.0% vs 37.7%), has no dependency on
the same-day HARD_SWISH resolver fix, and leaves more headroom for future
species expansion. 1g (93.86%) has the best raw accuracy in the chain but
cannot be deployed to H7 at all under the current toolchain (`BATCH_MATMUL`
has no TFLite Micro kernel).

| Stage | Description | INT8 Acc (mean ± sd) | Avg train/seed | Model size | Flash used | Flash % of 768KB | Arena used | External SDRAM? |
|---|---|---|---|---|---|---|---|---|
| 1a | Standard Conv2D CNN (baseline) | 91.76% ± 0.68 | 22.9 min | 1,669,384 B | N/A — model alone exceeds budget | N/A | N/A | N/A |
| 1b | DS-CNN | 91.57% ± 0.92 | 28.2 min | 297,056 B | 547,752 B | 71.4% | 1.09 MB | YES |
| 1c | DS-CNN + SE | 92.75% ± 0.64 | 29.0 min | 386,384 B | 637,080 B | 83.1% | 1.46 MB | YES |
| 1d | DS-CNN + residual | 90.88% ± 1.06 | 29.1 min | 302,296 B | 552,992 B | 72.1% | 2.17 MB | YES |
| 1e | DS-CNN + SE + residual | 92.43% ± 0.75 | 33.5 min | 386,632 B | 637,328 B | 83.2% | 2.18 MB | YES |
| 1f | SE + residual, wide | 92.31% ± 0.19 | 61.5 min | 466,776 B | 717,472 B | 93.6% | 4.34 MB | YES |
| 1g | + attention | **93.86% ± 0.84** | 44.0 min | — | not flashable — `BATCH_MATMUL` not in H7 TFLite Micro op set | — | — | — |
| 1h | attention, wide | 93.56% ± 0.71 | 65.7 min | — | not flashable — same `BATCH_MATMUL` gap | — | — | — |
| 1i | inverted residual | 91.75% ± 0.85 | 30.0 min | 265,320 B | 778,160 B | 37.1% | 779,412 B (0.74 MB) | YES |
| 1j | hardsigmoid, 5×5 DW | 92.49% ± 0.87 | 27.5 min | 273,904 B | 786,744 B | 37.5% | 779,556 B (0.74 MB) | YES |
| 1k | stacked residual, hardswish | 93.65% ± 0.25 | 33.2 min | 666,008 B | not flashable — overflows budget by 124,064 B | N/A | N/A | N/A |
| 1l | hardswish ablation | 93.23% ± 0.85 | 27.3 min | 276,144 B | 790,344 B | 37.7% | 779,908 B (0.74 MB) | YES |
| 1m | SE + stochastic depth | 92.22% ± 0.41 | 28.4 min | 225,536 B | 476,224 B | 35.2% | 775,844 B (0.74 MB) | YES |
| 1n | WrenNet-style learnable freq warp | 91.57% ± 0.66 | 27.5 min | 230,792 B | not flashable — kernel limit, see note | N/A | N/A | N/A |
| **1o** | **MBv3-matchbox / FCN epilogue (promoted)** | **92.77% ± 0.71** | 24.5 min | 198,448 B | 450,504 B | 34.0% | 778,292 B (0.74 MB) | YES |

Notes:
- **1g/1h** (attention, `BATCH_MATMUL`) and **1k** (666KB INT8 model, overflows
  the 768KB flash budget by 124,064 B) are the three non-flashable stages.
  1k's failure is a model-size issue, not an arena/SDRAM one.
- **1l**'s H7 deployment required a resolver fix (`HARD_SWISH` wasn't
  originally registered in the sketch's fixed op set — a real TFLM kernel
  exists for it, unlike `BATCH_MATMUL`, so this was a straightforward
  2-line fix, verified on real hardware). 1l's single best seed (42)
  scored 94.00% INT8, the highest individual result in the chain.
- **1n** (WrenNet-style learnable frequency warp) is not H7-flashable for a
  different reason than 1g/1h/1k: its single `CONCATENATION` node has 64
  inputs, exceeding the vendored TFLM kernel's hardcoded `kMaxInputNum = 10`
  (`concatenation.cpp`, stack-allocated `RuntimeShape` arrays). This is an
  architectural mismatch with the current kernel build, not a missing-op
  resolver gap — fixing it means patching vendored kernel source with
  stack-usage implications, not attempted (would need explicit sign-off
  before touching third-party library internals).
- Researched 2026-11-25 whether switching to ST Edge AI Core (successor to
  the deprecated X-CUBE-AI) would help: HARD_SWISH is supported there and
  would likely have unblocked 1l's gap without the sketch-level fix, but
  attention/MultiHeadAttention support remains largely unresolved on that
  toolchain too — the 1g/1h `BATCH_MATMUL` gap would likely persist either
  way.
- Training times are wall-clock per seed on `tf215_gpu` (single GPU, shared
  machine) — not a controlled benchmark, just useful for context.

---
# 🔒 MobileNetV3-Small width sweep — v2.0 15sp, ImageNet-pretrained (completed 2026-12-04)

Script `benchmarks/e3_mobilenetv3_lr_sweep.py` (real `MobileNetV3Small(weights='imagenet')`, frozen warmup + fine-tune,
warmup LR 3e-3, 64x184 front end, site-grouped 80:10:10 split, CPU). Runner `benchmarks/run_width_sweep_only.sh`.
Results: `benchmarks/logs_15sp_gapfill/results_e3_width_15sp/`. Width 0.5 not run (no Keras ImageNet weights for alpha=0.5).

| Width | Size (KB) | Seed 42 | 100 | 786 | 7 | 2020 | FP32 mean ± sd | INT8 mean ± sd |
|---|---|---|---|---|---|---|---|---|
| 0.75 | 800.7 | 75.64 / 38.57 | 75.40 / 39.03 | 76.91 / 42.03 | 77.02 / 40.42 | 74.71 / 38.45 | 75.94 ± 1.00 | 39.70 ± 1.52 |
| 1.0 | 1194.8 | 75.06 / 44.23 | 74.94 / 51.62 | 75.17 / 50.00 | 73.79 / 45.73 | 73.21 / 41.34 | 74.43 ± 0.88 | 46.58 ± 4.21 |

(cells = FP32 / INT8 %). Large INT8 drop is real (checked conversion/eval code: inputs clipped to [0,1], full-train-set
calibration; only flaw is truncation instead of rounding at input quantisation, <=1 LSB). Attributed to MobileNet's known
PTQ fragility (Krishnamoorthi 2018; Sheng et al. 2018; Nagel et al. 2019). Folded into `mynanet_acm_tecs.tex`
tab:mobilenet_baseline (Phase 1) on 2026-12-04. The older 12-class tab:s1_mobilenet (~93% INT8) is NOT comparable.
Follow-up: MobileNetV2 width sweep (0.5/0.75/1.0 x 5 seeds) queued via `benchmarks/run_mbv2_width_sweep_queue.sh`.

## 1q-16mel LOSO — v2.0 15sp (done 2026-12-05)
Same 5 fold CSVs + seed 42 as 1o's 15sp LOSO; `develop/run_loso_1q_15sp_gpu.sh` (~1 h on GPU).
Fold FP32/INT8: 0 92.36/92.18, 1 92.96/93.29, 2 89.44/89.33, 3 90.67/90.67, 4 89.39/89.21. Mean INT8 **90.94 ± 1.78** (FP32 90.96 ± 1.64). In `tab:loso`.

## Overwritten result folders — audit 2026-12-06
**1o rerun DONE 2026-12-07 (CPU, `_rerun20261206` dirs):** s42 FP32 92.26 / INT8 **92.15**, s100 92.49 / **92.61**.
**1o canonical 15sp now = 92.15/92.61/92.26/93.30/93.42 → 92.75 ± 0.59** (was 92.77 ± 0.71 from logs). Paper fully updated
(all 1o-dependent numbers, significance rows, LOSO Δ −0.95, per-class table regenerated from current 5 dirs: macro-F1 0.925 ± 0.006).
Audit of 80 folders (1a–1o + 1q, 5 seeds) vs original training logs. 7 overwritten because output dir names encode only hyperparameters:
| Variant | Seed | Original INT8 (log) | Folder now | Overwritten by |
|---|---|---|---|---|
| 1o | 42 | 91.80 | 92.15 | split-ratio 80:10:10 mixup (12-05) |
| 1o | 100 | 93.07 | 92.38 | 1o hparam ablation mixup (11-29) |
| 1q-16mel | 42/100/786/7/2020 | 92.73/91.69/92.03/91.69/93.19 (92.27±0.60, GPU) | 92.61/91.22/92.61/92.49/91.80 (92.15±0.62, CPU) | CPU run_1q_15sp_sequential.sh (12-03/04) |
Original values survive in `develop/logs_1a_1o_v2/` and `develop/logs_1q_15sp/1q_16mel_gpu_rand*.log`. Per-class 1o table (11-25) predates overwrites.
**Resolution (option C, 2026-12-06):** paper cites the 1q CPU set (92.15 ± 0.62, files on disk); 1o seeds 42/100 being rerun on CPU into `..._rerun20261206` dirs (`develop/run_1o_rerun_s42_s100_cpu.sh`). 1o/1q scripts now take `--run_tag` and refuse to overwrite a finished dir without `--overwrite`.

## KWS peers 5a–5d on v2.0 15sp (64x300, 5 seeds) — folded into tab:fiveseed 2026-12-06
| Peer | INT8 per seed (42/100/786/7/2020) | Mean ± sd | INT8 size |
|---|---|---|---|
| 5a MatchBoxNet | 83.26/85.68/82.56/84.64/82.68 | 83.76 ± 1.21 | 166.1 KB |
| 5b DS-CNN-L (post stride fix) | 85.33/84.06/84.76/85.33/85.33 | 84.96 ± 0.56 | 400.8 KB |
| 5c BC-ResNet-8 | 85.45/84.18/86.84/89.49/89.03 | 87.00 ± 2.27 | 619.7 KB (>512 KB) |
| 5d TC-ResNet-14 | 86.49/88.11/86.61/85.80/86.84 | 86.77 ± 0.84 | 365.2 KB |
YAMNet 15sp: first attempt crashed (no tensorflow_hub); rerunning 2026-12-06 on CPU in env `tf215_yamnet` (`benchmarks/run_yamnet_15sp.sh`).

## 15sp paired significance (exact sign-flip n=5, bootstrap CI) — tab:significance 2026-12-06
SUPERSEDED for 1o rows — see paper tab:significance (1o rerun set): 1o−1l −0.49 p=.56; 1o−1j +0.26 p=.56; 1o−1m +0.53 (+0.09,+0.99) p=.125; 1o−1i +0.99 p=.19; 1o−1e +0.32 p=.44; 1q−1o −0.60 (−1.37,+0.14) p=.31.
1o−1l −0.46 (−1.67,+0.74) p=.50; 1o−1j +0.28 p=.75; 1o−1m +0.55 p=.25; 1o−1i +1.02 (+0.02,+1.87) p=.19; 1o−1e +0.34 p=.56;
1q−1o −0.62 (−1.55,+0.30) p=.375; 1j−1e +0.07; 1j−1l −0.74; 1j−1i +0.74 (+0.25,+1.27) p=.125; 1j−1m +0.27; 1m−1i +0.46;
1e−1c −0.32; 1f−1e −0.12; 1g−1e +1.43 (+1.02,+2.06) p=.0625 (min attainable).

## YAMNet frozen-embedding baseline — v2.0 15sp (done 2026-12-07)
`benchmarks/run_yamnet_15sp.sh`, env `tf215_yamnet`. Script fixed 2026-12-06: raw 16 kHz waveform input (was Griffin-Lim
reconstruction from mel), N_CLASSES from data (was hard-coded 12), MLP 256/dropout 0.3, embeddings+labels cached
(`logs_yamnet_15sp/results_e4_yamnet_15sp/yamnet_emb_splits_mip_80_10_10_sitegrouped.npz`).
| Head | 42/100/786/7/2020 | Mean ± sd |
|---|---|---|
| Linear (Keras) | 46.77/47.00/48.15/43.65/47.23 | 46.56 ± 1.71 |
| MLP 256 | 53.58/51.85/52.77/52.31/55.08 | 53.12 ± 1.27 |
| LogisticRegression(C=1, max_iter=3000) on StandardScaler embeddings | deterministic | **58.43** (train 97.15) |
Gap to 1o (92.75): 34.3 pp. Folded into sec:yamnet + tab:s7_yamnet.

## New 15sp figures (2026-12-07), scripts in Paper4_MynaNet_JAIADS/
- `make_accuracy_vs_size_15sp.py` → fig:pareto; `make_arena_vs_flash_15sp.py` → fig:arena_vs_flash (H7 seed-42 arenas);
  `make_int8_drop_15sp.py int8_drop_15sp_data.json` → fig:int8drop; `benchmarks/make_confusion_1o_15sp.py` → fig:confusion
  (5-seed pooled; recomputed accuracies match every training_report exactly; cache `confusion_1o_15sp_cache.npz`).
  Top confusions: Flowerpecker→Ornate Sunbird 16.7%, Sunbird→Flowerpecker 8.7%, Pied Fantail→Tailorbird 8.4%.

## 15sp open-set recognition (OSR) — 1o, done 2026-12-07 (`osr/osr_15sp.py`, out `~/mynanet_results/osr_15sp/`)
Replaces the 12-class E1/E2 study. Features from 1o_fcn_epilogue.py's own 64x184 front end (osr_common.py is the
OLD 64x300 front end — do not use for 15sp models). Tier 1: first 1,200 SEABAD negatives. Tier 2: the 16 SEA-BIRD30
species not among the 15 trained (75 clips each). All six rules on INT8 dequantised logits/embedding (5 seeds);
FP32 only for s42/s100 (786/7/2020 original dirs kept no model_fp32.keras). Every seed reproduces its INT8 accuracy.
Best: tier1 Mahalanobis AUROC 0.988 ± 0.001 (FPR95 0.051); tier2 MSP 0.781 ± 0.013 (FPR95 0.720), entropy 0.780.
INT8−FP32 paired ΔAUROC ∈ [−0.005, +0.002] all rules/tiers. Folded into sec:osr, tab:osr, appendix S6.
Pitfalls found: osr_common.int8_logits rounds+clips inputs (training eval truncates) → 1-clip accuracy diffs;
experimental_preserve_all_tensors disables XNNPACK → reference kernels flip ~0.5% of argmaxes.

## 15sp SNR terciles (1o, 5 seeds pooled; `benchmarks/snr_terciles_1o_15sp.py`, no inference — uses confusion cache)
Cuts 9.7 / 18.0 dB (median 13.5). Error: low 9.9%, mid 9.8%, high 2.1%. In tab:snr.

## 12-class leftovers removed from paper 2026-12-07
Appendix S1 (MobileNetV3 12-class sweep) deleted; appendix S2 regenerated as 15-class 5-seed FP32/INT8 table;
comparison table CV backbones (SqueezeNet/ShuffleNet, 12-class) replaced by 15sp MobileNetV2/V3 rows; parameters
now 15-class (1o 120,887; 1j 193,783); decision-tree figure redrawn with 15sp numbers. STILL 12-class in paper:
hardware latency/energy/power section (needs board session — bench sketches ready in
`argus/h7_bench_1o15_sdram/` and `argus/h7_bench_1q15/`, 50-inference summary), and the mel sweep (15sp rerun running).

# 🔒 CURRENT STRONGEST MODELS (12sp campaign, 2026-08-27)
---

Source: `develop/RUNNING_1Q.md` items 9–13. 85-run campaign, 3 "legs", zero failures,
completed 2026-08-27 02:05. **LEG1 is the directly-comparable ranking** — 14
architectures, all at the same 64×184 mel-frame input, n=5 seeds each, 12-species.
LEG2/LEG3 use a different input config (see notes) and are not directly poolable
into the LEG1 ranks.

### Top 5 — LEG1 (64×184 input, 12-species, INT8, n=5 seeds)

| Rank | Model | INT8 mean ± sd | Deployable on H7? |
|---|---|---|---|
| 1 | 1k | 95.86 ± 0.73 | ✗ — 650 KB INT8, 27% over 512 KB flash budget; 5 pooling stages also exclude it from 16-mel. Architecture-search ceiling reference only, not a candidate. |
| 2 | **1o** | **95.53 ± 0.42** | ✓ — strongest *deployable* LEG1 result |
| 3 | 1j | 95.47 ± 0.40 | ✓ |
| 4 | 1h | 95.17 ± 0.63 | ✗ — BATCH_MATMUL (attention) unsupported on H7 |
| 4 | 1i | 95.17 ± 0.30 | ✓ (tied 4th) |

Not in LEG1 but relevant to "strongest overall": **1q-64mel scored 95.50 ± 0.37** in
LEG3 (its own native 64-mel config, run separately from the LEG1 sweep) — effectively
tied with 1o (95.53%) and would rank #2–3 if pooled with LEG1, but the two legs were
not run as one directly-paired comparison. 1q-64mel additionally has full real-hardware
characterization (see below), which none of the plain LEG1 entries have yet.

### Previous top 3 (from the older "🔒 LOCKED MODEL HIGHLIGHTS" table below, 64×300 input, 5-seed, 2026-07-24)

| Rank | Model | INT8 mean ± sd | Size |
|---|---|---|---|
| 1 | 1l | 94.58 ± 0.59 | 269.3 KB |
| 2 (tied) | 1o | 94.56 ± 0.58 | 193.7 KB |
| 3 | 1j | 94.14 ± 1.11 | 267.1 KB |

⚠️ **Not comparable to the LEG1 table above** — different mel-frame input size (64×300
vs 64×184), different front-end convention (this older run predates the 2026-08-25
`fmin=100.0` standardization applied across 1a–1m). Shown here only because the user
asked for "the previous top 3" alongside the new top 5, not as an apples-to-apples merge.

### Real Portenta H7 hardware characterization (2026-08-27, n=10 cycles each)

Only 3 variants have been measured on real hardware end-to-end (arena, latency, power,
energy) — this is the only place actual on-device numbers exist in this project:

| Variant | Arena | Infer latency | Power | Infer energy | Accuracy (12sp) |
|---|---|---|---|---|---|
| 1q-16mel | 208 KB **internal SRAM** | 279.2 ± 13.3 ms | 1140.6 ± 11.5 mW | 318.5 ± 15.3 mJ | 94.83 ± 0.77 |
| 1q-64mel | 754 KB **SDRAM** (736.6 KB measured requirement — will not fit in 512 KB SRAM) | 1696.4 ± 96.8 ms | 1171.4 ± 11.0 mW | 1986.7 ± 106.0 mJ | 95.50 ± 0.37 |
| 1o | 1224 KB **SDRAM** | 2394.9 ± 78.3 ms | 1164.2 ± 8.5 mW | 2788.4 ± 100.8 mJ | 95.53 ± 0.42 |

- Power draw is nearly flat across all three (1141–1171 mW) — SDRAM's cost is almost
  entirely *latency*, not power draw.
- **1q-64mel is a strict improvement over 1o** on every axis that matters for
  deployment (accuracy, latency, arena size) while both need SDRAM — 29% faster infer,
  smaller SDRAM footprint, accuracy statistically tied.
- **For battery-powered field deployment, recommendation is 1q-16mel as the default**
  (fits internal SRAM, no SDRAM needed, 6.24× less energy per inference than 1q-64mel,
  8.75× less than 1o) — the ≤0.7pp accuracy cost is judged worth it for multi-year
  battery life; 1o/1q-64mel are the right call only when power is not the constraint
  (mains-powered / frequently serviced).
- This hardware run also caught and fixed a real power-measurement bug (INA219 was
  reading an unloaded circuit for every *prior* MynaNet power number in this project —
  treat any older "power=0.0 mW" or pre-2026-08-27 wattage figures elsewhere in this
  file as suspect).

### 14-species scalability probe (2026-08-27)

| Variant | 12sp | 14sp | Δ |
|---|---|---|---|
| 1o @ 64×184 | 95.53% | 94.79 ± 0.59 | −0.74 pp |
| 1o @ 16×184 | 95.11% | 93.64 ± 0.56 | −1.47 pp |
| 1q-64mel | 95.50% | 95.07% (n=5) | −0.43 pp |
| 1q-16mel | 94.83% | 93.36% (n=5) | −1.47 pp |

All degrade gracefully 12→14sp (0.4–1.5pp); smaller (16-mel) front ends lose more
headroom than 64-mel ones.

### 30-species scalability point — SEA-BIRD30 — now 5-seed, folded into the paper (discovered 2026-09-01)

> ⚠️ **Superseded 2026-09-01**: the single-seed numbers immediately below are
> stale. `mynanet_acm_tecs.tex` (§Taxonomy scaling, `tab:resolution_factorial`)
> now has real **5-seed** 30sp results — completed on another machine at some
> point after 2026-08-30 and folded straight into the paper without this
> repo's docs being updated. **Authoritative 5-seed 30sp numbers (INT8, from
> the paper's resolution factorial, 42/100/786/7/2020):**
>
> | Config | 12sp | 30sp | Δ |
> |---|---|---|---|
> | 1o, 64-mel/184fr (native) | 95.66 ± 0.23 | **90.98 ± 0.49** | −4.68 pp |
> | 1o, 64-mel/300fr | 95.61 ± 0.47 | 91.40 ± 0.42 | −4.21 pp |
> | 1o, 16-mel/184fr (forced, not a deployment candidate) | 95.08 ± 0.82 | 89.04 ± 0.28 | −6.04 pp |
> | 1o, 16-mel/300fr | 94.83 ± 0.38 | 89.12 ± 0.48 | −5.71 pp |
>
> Mel resolution's benefit grows sharply with taxonomy size (+0.58–0.78pp at
> 12sp, not individually significant, vs. +1.94–2.28pp at 30sp, p=0.0625,
> clean 5/5-seed sweep) — temporal resolution (184 vs 300 frames) stays null
> at every taxonomy size. **No raw result directories for this 5-seed run
> exist on this Linux machine** (`/Volumes/Evo/SEA-BIRD30/` here has only
> `metadata/`/`wavs/`, no `training/` results dir) — treat the paper's `.tex`
> as the source of truth for these numbers pending raw logs turning up.
> Does **not** cover 1q (only 1o's own front-end variants ran in the
> factorial).

> ✅ **1q's own 5-seed 30sp data — found 2026-09-05, this Linux machine.**
> The single-seed numbers below (85.56%/89.50%, seed 42 only) are stale too —
> a **complete 5-seed sweep for both 1q-16mel and 1q-64mel already exists**
> at `develop/results_mygardenbird_1q_linux/1q_mynanet16x184_30sp_mels{16,64}_drop05_rand{42,100,786,7,2020}_warm70_mixup0.2_linux/`
> (all dated 2026-08-31, `1q_mynanet16x184.py` run with `--n_mels 16` and
> `--n_mels 64` respectively — the same script produces both variants via
> the mel-count flag). Verified real and complete: 90 epochs each (70 warmup
> + 20 finetune), 30 classes, training_report.txt timestamps confirm clean
> start-to-finish runs, not partial/errored.
>
> | Config | INT8 mean ± sd (n=5) | FP32 mean ± sd (n=5) |
> |---|---|---|
> | 1q-16mel, 30sp | **88.50 ± 0.38** | 88.49 ± 0.44 |
> | 1q-64mel, 30sp | **91.07 ± 0.91** | 91.04 ± 0.94 |
>
> Per-seed INT8 — 1q-16mel: 42→89.00, 100→88.00, 786→88.56, 7→88.28,
> 2020→88.67. 1q-64mel: 42→91.67, 100→91.33, 786→89.56, 7→91.83, 2020→90.94.
>
> This closes the ARGUS PHD contribution plan's item B4 as far as data
> existing goes — its claim that "1q-64mel@30sp has no result at all" was
> wrong; the data was sitting undiscovered in `develop/`, not missing. Cross-
> reference against `mynanet_acm_tecs.tex`'s own 1o-only factorial (90.98 ±
> 0.49 at 64-mel/184fr, 89.04 ± 0.28 at 16-mel/184fr, same seeds): 1q tracks
> close to but consistently below 1o at both mel resolutions (1q-64mel
> −0.09pp software-adjacent difference is within noise; 1q-16mel is actually
> **−0.54pp lower than 1o's forced-16mel result**, small but consistent
> direction). Whether this is folded into the paper/thesis as a full second
> factorial row is a write-up decision, not further data collection.

> ✅ **TCN 2g's own 5-seed 30sp data — trained 2026-09-09, this Linux
> machine, `Conda/tcn/2g_RECONSTRUCTED_8l64ch_k3.py`.** Directly answers
> the open question the TCN spinoff paper's own Discussion left as future
> work (Paper9, §6.6 "Generalisation and limitations"): does the 1D-vs-2D
> gap hold, narrow, or widen as taxonomy size grows? Same protocol as the
> trusted 12sp run (warmup=70, dropout=0.05, mixup=0.2, seeds
> 42/100/786/7/2020), run from a SEA-BIRD30-specific working directory
> (`/Volumes/Evo/SEA-BIRD30/training/tcn_2g/`) to avoid the pre-refactor
> script's output-dir naming always claiming "mygardenbird" regardless of
> dataset (see `Conda/tcn/refactored/` for the dataset-independent fix).
>
> | Config | INT8 mean ± sd (n=5) | FP32 mean ± sd (n=5) |
> |---|---|---|
> | 2g (TCN), 30sp | **83.40 ± 0.50** | 83.29 ± 0.42 |
>
> Per-seed INT8: 42→83.50, 100→83.28, 786→84.22, 7→83.00, 2020→83.00.
>
> **The gap widens, sharply.** At 12sp, 2g trails 1o by 2.52pp (93.14 vs
> 95.66). At 30sp, 2g trails 1o's own native-config 30sp result by
> **7.58pp** (83.40 vs 90.98) — the gap **exactly triples**, not just
> persists. Welch's $t$-test from summary statistics (mean±sd; 1o's raw
> per-seed 30sp values aren't on this machine, so this is not the paired
> test used for the 12sp comparison — see caveat below): $t=24.1$,
> $\mathrm{df}\approx8$, $p<0.000001$. This is a real, measured answer to
> the open hypothesis in the TCN paper's Discussion (Section~6.6): spectral
> pooling's information loss *does* matter more as more acoustically
> similar species compete for the same collapsed frequency representation
> — the gap is not driven mainly by a fixed, taxonomy-independent
> mechanism (e.g. causal padding alone), since that would predict a
> roughly constant gap, not one that triples.
> **Caveat**: this is a mean-vs-mean comparison against 1o's already-cited
> 30sp mean±sd, not a seed-paired test — 1o's raw per-seed 30sp numbers
> live on another machine (same limitation already noted above for the 1q
> comparison). The comparison is still informative given how large the
> gap is relative to either model's own seed-to-seed spread (2g: ±0.50pp;
> 1o: ±0.49pp — a 7.58pp gap dwarfs both).

**Original note, now stale (single-seed record kept for history):**

**New dataset, lives outside this repo**: `/Volumes/Evo/SEA-BIRD30/` (training scripts
in `/Volumes/Evo/SEA-BIRD30/training/`, metadata in `/Volumes/Evo/SEA-BIRD30/metadata/`
— `target_species.csv`, `splits_mip_80_10_10.csv`, 6,393 recordings / 18,001 clips
overall). Not the same tree as `mygardenbird16khz`. Fixed 90/60/450 (train/val/test-per-class)
split, 30 classes confirmed by row-count in both classification reports below.

| Model | Config | FP32 | INT8 | INT8 size | Runtime | Seeds |
|---|---|---|---|---|---|---|
| 1o | `1o_mbv3_matchbox`, 64-mel, no aug | 89.39% | **89.50%** | 195.7 KB | 59m 6s | **1 (seed 42 only)** |
| 1q-16mel | `1q_mynanet16x184`, 16-mel, no aug | 85.39% | **85.56%** | 195.7 KB | 12m 25s | **1 (seed 42 only)** |

- **1o beats 1q-16mel by 3.94pp INT8** at 30 species (89.50 vs 85.56) — a much larger
  gap than either showed at 12sp (95.53 vs 94.83, only 0.70pp) or 14sp (94.79 vs 93.64,
  1.15pp). The 16-mel front end's degradation gets worse, not just linearly continues,
  as species count grows — consistent with the already-noted "smaller front end has
  less headroom" pattern, but this is the first point steep enough to call it a trend
  rather than noise.
- **Neither run is multi-seed** — see `CLAUDE.md` outstanding item #1 (30sp multi-seed
  retrain). Do not treat 89.50%/85.56% as a stable mean.
- **Resolved path note**: `results_mynanet1q_16mel_30sp/logs/train.log` logs
  `predictions.csv` as written under `/Volumes/Evo/MyGardenBird29/...` — **explained by
  the user (2026-08-30): `MyGardenBird29` was renamed to `SEA-BIRD30` to reflect the
  actual species count.** Just a stale hardcoded path string from before the rename,
  not a data-provenance issue; both classification reports confirm 30 classes were
  correctly trained/evaluated. The `predictions.csv` itself may still be sitting under
  the old path name if that volume/mount still exists somewhere, or may simply not
  have been written — not otherwise chased down.
- 30sp results directories also contain `results_stage9_30sp/` (EfficientNetB0 +
  MobileNetV3Small pretrained baselines, macOS, seed 42 only — not yet read/summarized
  here) and `results_tailornet_30species/`, `results_triple_confusion*/` (unread) —
  worth a follow-up pass if the 30sp point needs more than the two MynaNet rows above.

### Picidae cross-dataset benchmark — STOPPED 2026-08-30 (not a settled generalization claim either way)

**Plan written**: `/Volumes/Evo/datasets/Picidae/training/PLAN_PICIDAE_BENCHMARK.md`
(lives outside this repo — user instruction 2026-08-30: all Picidae-benchmark
artifacts, `.md` included, go in `/Volumes/Evo/datasets/Picidae/training/`, not
`mynanet/develop/`, organized into `py/`/`wav/`/`cache/`/`metadata/`/`results/`
subfolders, not a flat dump). Benchmarks top MynaNet candidate(s) (1o primary,
1q-16mel secondary) on **Picidae** (Vidaña-Vila et al. 2017, 7 European
woodpecker species, Xeno-canto sourced), a structurally different dataset from
every other MynaNet benchmark: **13 classes** (6 species × call-type + Silence,
not species-only), **variable clip length** (1.0–10.5s, event-cropped, no fixed
3s window), **mixed 44.1/48 kHz** source audio, **no existing flat_dir/splits
CSV** — all needs building from scratch. Dataset at
`/Volumes/Evo/datasets/Picidae/PicidaeDataset/` (1,669 real `.wav` files after
excluding macOS `._*` junk).

**Goal is architecture generalization, not transfer learning** (confirmed
2026-08-30): trains from scratch (random init) on Picidae, not fine-tuned from
mygardenbird/SEA-BIRD30 weights. Trains each model twice: once on a
naive-random 80:10:10 split, once on a source-disjoint MIP split.

**Windowing rule for clips ≥3s, fully specified 2026-08-30**: N =
floor(duration/3) fixed-3s windows, start times via `linspace(0, duration-3,
N)` — e.g. 3–6s duration → 2 windows (start-anchored + end-anchored); 6–9s →
3 windows (start, center, end); generalizes cleanly, small overlap allowed
when duration isn't an exact multiple of 3. Resample/mono-downmix: low
concern (most files already mono), just reuse the existing MynaNet resample
call.

**MIP split — custom splitter, not a copy of Stage8** (decided 2026-08-30):
`MyGardenBird/pipeline/Stage8_splitter_mip.py` is reused as the algorithmic
reference (its PuLP/CBC MIP formulation is trustworthy and shared across
every `splits_mip_*.csv` in this project) but Picidae gets its own script
that reads `source_recording_id` directly from Phase 1's manifest CSV,
sidestepping Stage8's filename-parsing convention (`stem.split('_')[0]`,
incompatible with Picidae's native hyphenated names) and its
MyGardenBird-specific `config.py` output-path constants entirely, rather than
patching around either.

**Checked the Picidae paper (2026-08-30, in full)**: no train/test split is
prescribed anywhere — it's a pure Data Descriptor (dataset-release) paper,
not a benchmark paper. Its own "500ms sliding window" (§3) is unrelated
feature-extraction methodology for a downstream detector, not a split
protocol — do not confuse with this plan's own 3s windowing.

**Phase 1 complete and verified 2026-08-30**: `py/prepare_picidae_clips.py`
run to completion, zero failures. 1,669 real source clips (161 unique
Xeno-canto recordings) → **2,142 fixed-3s/16kHz/mono windows** written to
`wav/<ClassFolder>/<file_id>.wav`, manifest at `metadata/clips_manifest.csv`.
Verified via ffprobe (exact 16kHz/3.000s/mono on sampled outputs, correct
padding on short clips, correct window count on a 49s clip) and disk-vs-
manifest count cross-check (exact match, all 13 classes). **Two real bugs
found and fixed during implementation**: (1) one Xeno-canto recording is
often split into several numbered Picidae sub-clips — needed the sub-clip
index in the derived file_id, source_id alone collided; (2) **the same
source+sub-clip-number can appear in TWO DIFFERENT classes** — a bird class
and `Silence`, from the same field recording (confirmed **intentional
dataset design** by the user: "for detection, the same recording can be
used to extract bird and no-bird samples at diff points in the file") —
needed the class itself in the file_id too. Final scheme:
`<source_id>_<class_slug>_s<subclip_idx>_w<window_index>`. This also settled
the source-grouping-scope question for Phase 3's splitters in favor of
**global** grouping (one source → one split, across ALL classes including
Silence, not per-class like Stage8's original default) — a Silence excerpt
and its paired bird-call excerpt from the same recording share background/
channel characteristics, so keeping them in different splits would be a
leakage channel.

Also confirmed: Silence is more class-imbalanced after windowing than raw
clip counts suggested (976 windows vs. 146 for the next-largest class, since
Silence source clips run longer on average) — flagged for Phase 3/4
training-time handling (class weighting / mixup), not a Phase 1 defect.

**Phase 3 complete, all training done as of 2026-08-30 — headline result:
1o on the MIP split, unweighted, 5-seed mean 86.13 ± 1.94% INT8** (range
84.43–88.21%). Full detail in the plan doc's Sections 6a/6b; key points:

- **The MIP split beats every naive-split variant tried, by a large
  margin**: naive's best (unweighted, single-seed) was 79.37% INT8; MIP's
  5-seed mean is 86.13%, +6.76pp even against naive's best case. The naive
  split's own worst weakness — `DendrocoposMajor-call` completely
  undetected (0.00 P/R) on every naive-split variant regardless of training
  recipe, because its naive-split test set was only 2 examples — is fully
  and robustly resolved on MIP across all 5 seeds (0.93–1.00 P, 0.87–0.93 R)
  because MIP's balanced-by-design allocation gives it 15 real test
  examples. **A better split beat every training-recipe fix tried.**
- **`--class_weight` and `--mixup` both made things WORSE on this dataset**,
  not better — tried class_weight+mixup together (−6.75pp vs. unweighted)
  and class_weight alone (−3.58pp), on the naive split. Neither fixed the
  target class (still 0.00/0.00 in both), and class_weight+mixup together
  additionally destabilized other classes on this small a dataset (2,142
  windows total). **Recommendation: don't reach for class_weight/mixup on
  Picidae-scale datasets** — fix the split instead.
- **Open, unresolved**: `DendrocoposMinor-call` is 0.00/0.00/0.00 on the MIP
  split on **every single one of the 5 seeds** — not noise, a real
  seed-independent confusion. Suggestive but unconfirmed evidence points to
  `DendrocoposMedius-call` as the likely sink (0.54–0.57 precision despite
  1.00 recall in the two seeds inspected) — needs an actual confusion-matrix
  read (PNGs exist per-seed but haven't been read) before stating this as
  fact.
- **Real bug found and fixed mid-benchmark**: the training script's
  auto-generated output directory didn't encode which splits CSV was used
  or whether `--class_weight` was set, so 3 of the first 4 runs silently
  overwrote each other's saved artifacts on disk (only `.log` files, a
  separate stdout redirect, survived — the accuracy numbers reported here
  are correct because they were read from those logs, not the collided
  directories). Fixed in `py/mynanet_1o_picidae.py` before the 5-seed sweep
  — verify any pre-fix on-disk results (only Run 2/seed-42-MIP and the
  mixup run survived intact) before trusting them.

**STOPPED here, 2026-08-30 — user's explicit judgment: "this dataset is not
suitable to show off MynaNet flexibility."** The `DendrocoposMinor-call`
confusion was never investigated further, and the 1q-16mel secondary model
/ naive-split 5-seed sweep were never run. **Do not cite this benchmark as
a settled generalization claim in either direction** — the MIP-split
5-seed result (86.13 ± 1.94% INT8, `DendrocoposMajor-call` robustly fixed)
is real, reproducible evidence the architecture trains stably from scratch
on a structurally different, much smaller/harder dataset; but
`DendrocoposMinor-call`'s unanimous 0/5-seed failure was never explained
(genuine limitation vs. fixable confusion vs. data quirk all remain live),
and whether the ~86% ceiling reflects the architecture or just Picidae's
much harder data regime (2,142 windows vs. 7,200+ elsewhere; some classes
<50 training examples) was never disentangled. Full reasoning and caveats:
`PLAN_PICIDAE_BENCHMARK.md`'s "Final disposition" section (§8). **Do not
resume without a fresh explicit request.**

### WMWB (Western Mediterranean Wetland Birds) cross-dataset benchmark — COMPLETE, 92.22 ± 0.92% INT8 (Linux/CUDA, 2026-09-01, authoritative)

> ⚠️ **The macOS run below (93.24 ± 1.13% INT8, 2026-08-31) is a dry run —
> user confirmed 2026-09-01: ignore macOS numbers, Linux/CUDA is
> authoritative.** Kept below for historical narrative (per-class results,
> design decisions) but **do not cite the 93.24% figure or any macOS
> per-seed/per-class number**. The real headline number is the Linux/GPU
> 5-seed re-run below. **Raw macOS model outputs and logs deleted 2026-09-01**
> (`results_mygardenbird_1_darwin/`, `results/` under
> `/Volumes/Evo/WMWB/training/`) — only this write-up survives as a record.

**Linux/CUDA 5-seed re-run (`tf215_gpu`, GTX 1080 Ti), same config
(64×184, no augmentation, cosine LR, global norm, warmup 50 + finetune 20
epochs), same MIP split:**

| Seed | INT8 | FP32 |
|---|---|---|
| 42 | 92.80% | 92.94% |
| 100 | 91.97% | 92.38% |
| 786 | 92.94% | 93.21% |
| 7 | 90.72% | 90.72% |
| 2020 | 92.66% | 92.52% |
| **mean ± sd** | **92.22 ± 0.92%** | **92.35 ± 0.97%** |

Runtime ~13.4 min/seed avg (~67 min total), faster than the macOS dry
run's ~19–20 min/seed. **Path bug found and worked around**:
`mynanet_1o_wmwb.py`'s `DEFAULT_FLAT_DIR`/`DEFAULT_SPECTROGRAM_DIR` point
at `/Volumes/Evo/datasets/WMWB/training/...`, but the actual data on this
machine lives at `/Volumes/Evo/WMWB/training/...` (no `datasets/` prefix)
— same stale-path pattern as the `MyGardenBird29`→`SEA-BIRD30` rename.
Worked around with explicit `--flat_dir`/`--spectrogram_dir` overrides;
fix the script's defaults if this bites again. Full per-seed logs:
`/Volumes/Evo/WMWB/training/results_linux/`.

Seed 42 matched the macOS dry run's seed 42 exactly (92.80% both), but
seed 7 diverged sharply (90.72% Linux vs. 95.15% macOS, a 4.43pp gap —
by far the largest disagreement of any seed) — consistent with the
macOS run being an unreliable dry run rather than a platform-specific
accuracy difference.

**Plan written**: `/Volumes/Evo/datasets/WMWB/training/PLAN_WMWB_BENCHMARK.md`
(same outside-the-repo convention as Picidae). Second cross-dataset
generalization attempt for MynaNet (1o), run after Picidae was stopped —
**not a redo, a genuinely different and richer dataset**: 20 wetland-bird
species (Aiguamolls de l'Empordà Natural Park, Catalonia), 5,795 annotated
excerpts from 879 Xeno-Canto `.mp3` files, Audacity-format `.txt` labels
(the format that inspired this project's own `Stage4`/`Stage5` curation
pipeline, per the user). Paper (correctly identified after 2 mis-filed
Picidae-project PDFs were ruled out): Gómez-Gómez, Vidaña-Vila & Sevillano,
*Ecological Informatics* 75 (2023) 102014 — publishes its own
ImageNet-pretrained baselines (VGG16/ResNet50/MobileNetV2/EfficientNet-B0,
5-fold source-disjoint CV), giving this benchmark external numbers to
compare against that Picidae never had. `MobileNetV2`: every one of 20
classes >80% accuracy. `Ciconia ciconia` is the hardest class across all
four of their models — a dataset-native difficulty signal worth watching
independently of anything MynaNet-specific.

**Every applicable Picidae lesson carried forward explicitly from day one**
(not rediscovered mid-benchmark): naive-split comparison skipped entirely
(MIP already proven better); `--class_weight`/`--mixup` not used by default
(both hurt on Picidae); the output-directory collision bug is pre-fixed
(starting from the already-patched `mynanet_1o_picidae.py`, not the
original); 5 seeds from the start (not single-seed-then-sweep).

**Key design decisions, confirmed with user 2026-08-30**: keep MynaNet's
native 3s input (don't adopt WMWB's own 1s convention), but adopt the
paper's own **repeat-to-fill** strategy for events <3s (loop the
vocalization audio, not silence-pad like Picidae) — reconciles the
architecture's fixed input size with the paper's own fill philosophy rather
than picking one or the other wholesale. Split: this project's 80:10:10 MIP
convention (not the paper's 5-fold CV) — reuses Picidae's already-verified
global-source-grouping MIP splitter design. **Taxonomy: species-level, 20
classes** (not species×call-type like Picidae) — deliberate, matches the
paper's own framing for a real baseline comparison.

**Curiosity flagged for Phase 4**: `Dendrocopos minor` is a species in
BOTH Picidae and WMWB (different curated datasets, no leakage). Picidae's
`DendrocoposMinor-call` was the one class never fixed by better splitting
(0.00/0.00 across all 5 seeds) — if WMWB's `Dendrocopos minor` also
underperforms here, independent of Picidae's specific split/imbalance
issues, that's stronger evidence of a genuine species-level acoustic
difficulty rather than a Picidae-specific artifact.

**Phases 1–2 complete, Phase 3 (5-seed sweep) in progress, 2026-08-30.**
Phase 1: 7,211 fixed-3s windows from 5,796 labeled events (879 XC files, 20
species), verified via ffprobe + autocorrelation (loop-fill confirmed
exact). Phase 2: MIP split solved `Optimal` in 1.44s, objective 11
(near-perfect fit), 0/879 sources cross-class (unlike Picidae's 64% —
confirms WMWB's species-exclusive design), zero leakage independently
verified.

**⚠️ Everything below this point describes the macOS dry run — not authoritative,
kept for narrative/design-decision history only.**

**Seed 42 (of 5): 92.80% INT8** — well above both Picidae's 5-seed mean
(86.13 ± 1.94%) and the paper's own published baselines (MobileNetV2/
EfficientNet-B0, all <90% on at least one class). Two notable per-class
results: **`Ciconia ciconia` (the hardest class across all 4 of the
paper's own baseline models, e.g. MobileNetV2 only 83.4%) scores a perfect
1.00/1.00** here; **`Dendrocopos minor` (the SAME species that was
Picidae's one unresolved, seed-independent 0.00/0.00 failure) scores
0.98/1.00** — early evidence that Picidae's problem may have been
dataset/curation-specific rather than a fundamental MynaNet limitation,
though this needs confirmation across WMWB's remaining seeds before
treating Picidae's open question as answered by proxy. Zero classes at
0.00 precision/recall on this run (a real difference from Picidae).
Weakest: `Anas strepera`, 1.00 precision / 0.36 recall (support=11, small
sample, watch across seeds).

**FINAL 5-seed result (2026-08-31): 93.24 ± 1.13% INT8** (93.27 ± 1.05%
FP32), range 92.38–95.15%. Per-seed: 42→92.80%, 100→92.38%, 786→93.35%,
7→95.15% (best), 2020→92.52%.

- **Beats Picidae's own 5-seed MIP result decisively**: +7.11pp INT8 mean
  (93.24 vs. 86.13%), non-overlapping ±1sd ranges.
- **`Ciconia ciconia`: 1.0000/1.0000 on all 5 seeds, unanimously** — the
  class every one of the paper's own 4 baselines struggled with most,
  perfectly solved here with zero variance.
- **`Dendrocopos minor`: 0.98–1.00 precision, 1.00 recall on every
  seed** (perfect 1.00/1.00 on 2 of the 5). **This resolves the
  cross-benchmark question left open by Picidae**: the SAME species that
  was stuck at 0.00/0.00 across ALL 5 of Picidae's own seeds (see
  Picidae's §8 "Final disposition" above — never explained, root cause
  unconfirmed) performs essentially perfectly here, on a different
  dataset/curation/architecture-config. Strongest available evidence that
  Picidae's failure was dataset/curation-specific, not a fundamental
  MynaNet limitation — though this doesn't retroactively reopen or fix
  the (deliberately stopped) Picidae benchmark itself.
- **`Anas strepera` (n=11) is genuinely high-variance, not a systematic
  weakness**: recall across the 5 seeds was 0.36/0.18/0.82/0.73/0.55 —
  no trend, consistent with small-sample noise; precision stayed high
  (0.83–1.00) throughout.
- **No class ever hit 0.0000 precision/recall on any seed** — a clean
  result relative to Picidae's one permanently-stuck class.

**Operational incident during this sweep, worth remembering generally**:
seed 7's first attempt hung for ~80+ min with zero progress — root cause
was the Mac going to sleep during an un-caffeinated background run (looked
like severe thermal throttling at first, since seed 786 also ran
anomalously slowly for what's now suspected to be the same reason).
Diagnostic: check log-file mtime against wall-clock, not just whether the
process is listed — a genuinely slow run's log keeps advancing, a
sleep-stalled one's log timestamp falls further behind and stops moving
entirely. Fixed by wrapping the retry in `caffeinate -dimsu`; both the
retried seed 7 and seed 2020 then finished in the expected ~15 min. See
the run-env note in `CLAUDE.md` — **wrap long unattended macOS training
runs in `caffeinate` from the start**, not just as incident response.

Full plan and per-seed detail: `PLAN_WMWB_BENCHMARK.md`.

---
# 🔒 LOCKED MODEL HIGHLIGHTS — KEY VERIFIED NUMBERS (64×300 input, superseded for ranking)
---

**MynaNet candidate = model 1o** (1j backbone + MatchboxNet-style FCN epilogue), promoted
2026-07-24. Previously locked as 1j (InvRes + hard-sigmoid SE + 5×5 DW, MobileNetV3-style);
1j's numbers are kept below for reference — it remains the fallback if 1o's power draw
doesn't hold up.

**5-seed (42/100/786/7/2020) verified INT8 mean ± sd, fresh matched-vintage retrain 2026-07-24:**

| Model | Role | INT8 KB | INT8 % (Linux, 5-seed) | Notes |
|-------|------|---------|--------------------------|-------|
| **1o (MynaNet candidate)** | **Proposed deployed model** | **193.7** | **94.56 ± 0.58** | smallest MCU model; tightest spread alongside 1l; worst-seed 93.89% |
| 1j (previous MynaNet) | fallback | 267.1 | 94.14 ± 1.11 | worst seed-to-seed sd of any deployable model (worst-seed 92.64%); fixed-split single-seed 94.91 ± 0.56 was the old headline number |
| 1l | alt (hard-swish) | 269.3 | 94.58 ± 0.59 | tied-best mean with 1o, but 28% larger |
| 1i | compact alt | 258.7 | 93.92 ± 0.39 | smallest + fastest MCU model (pre-1o) |
| 1e | best DS-CNN | 377.2 | 93.97 ± 0.38 | most consistent DS-CNN |
| 2g | best TCN (1D) | — | 92.92 ± 0.11 | 1D ceiling; −1.99 pp vs 1j |
| 1n | EffNetB0 (pretrained) | 5126.6 | 91.58 (FP32 **95.42** ceiling) | not MCU; swish loses ~3.8 pp to INT8 |

> None of the pairwise deltas among 1e/1i/1j/1l/1m/1o reach significance (paired permutation p≥0.31, all bootstrap 95% CIs cross 0 — see `benchmarks/significance_results.md`). 1o's case rests on matching 1j's mean while cutting sd nearly in half and size by 28%, not a proven accuracy edge.

- **1j training ablation (12-class, single-seed, old headline numbers — not yet re-run for 1o):** mixup 80:10:10 = 94.91; 75:10:15 = **95.96**; 70:15:15 = 95.65; specaugment 80:10:10 = 94.35. → **mixup > specaugment by +0.56 pp**.
- **LOSO (1j, 5-fold):** 94.06 ± 0.98 INT8, −0.85 pp vs fixed split (within fold sd → ns). **LOSO not yet re-run for 1o.**

## Facts locked (do not re-litigate)
- **MIP split is source-disjoint.** 7,200 clips from 1,381 Xeno-canto sources (up to 10 clips/source; only 126 sources are singletons). The `mip_cbc` solver puts every source wholly in one partition → **0 sources cross train/val/test**. The fixed-split 94.91% is therefore NOT leakage-inflated — *not* because of one-clip-per-file (false), but because of source isolation. This is the direct R2 #7 answer; LOSO corroborates.
- **MBV3Small-from-scratch is training-unstable on this task (Series 3, Linux).** w0.5 & w0.75 collapse to **8.3% = chance (1/12)** for all seeds; w1.0 converges for only 2/3 seeds (93.1/94.3% INT8) and collapses on seed 42 → mean 65.3 ±40.3. FP32 ≈ INT8 = **convergence failure, not a quantization artifact**. Strong evidence that vision backbones don't transfer to MCU audio (I4); verify it isn't an LR/code artifact before publishing.
- **Best 1D TCN = 2g (no-residual) 92.92% INT8**, below every InvRes/DS-CNN MCU model → 2D ≻ 1D on 12-class (same dataset now).
- **BATCH_MATMUL unsupported on H7 TFLite Micro** → attention models 1g/1h not deployable; only non-attention (1a–1f, 1i–1m) produce H7-compatible `.tflite`.
- **1n EffNetB0 FP32 95.42% = dataset ceiling** (+0.5 pp over 1j); our 267 KB 1j beats the 5 MB pretrained net after INT8.

## Anticipated critical reviewer comments — all closed (2026-06-20)
(IDs map to the R2 Review Notes table below)

1. **Deployment latency 116 ms is estimated, not measured (B1/I6).** ✅ Fixed. Abstract, prose, and §7 notes updated to clarify: analytical H7 estimate 116 ms (upper bound from predecessor MAC count), measured CPU proxy 7.08 ms (single-threaded x86 INT8, 500 samples).
2. **Abstract number mismatches (I1/I2).** ✅ Fixed. Abstract + body text updated: Mixup-vs-SpecAugment +0.56pp (12-class); 2D-vs-1D +1.99pp (1j vs 2g, same-dataset, no cross-dataset caveat).
3. **Calibration claim without a metric (I3).** ✅ Fixed. Removed unsupported "improves calibration" claims from §2.5 (line 267) and §6.2 (line 923); rewrote to emphasize label smoothing robustness instead, which is well-documented in literature.
4. **MobileNetV3 baseline comparison was cross-platform (I4).** ✅ Fixed. Native 12-class MBV3 instability documented honestly: w0.5/w0.75 collapse (8.3%), w1.0 2/3 seeds converge (~93% INT8) but diverges on seed 42. Updated tab:final_comparison and §6.3 prose to report this as evidence that vision backbones don't transfer to MCU audio, supporting the narrative.
5. **TCN comparison was cross-dataset (I7).** ✅ Fixed. Replaced tab:tcn_ablation rows with 12-class Series 2 results (2a 88.84%, 2c 91.06%, 2g **92.92% INT8**); updated caption and prose to state 2g best at 1.99pp below 1j, same dataset.
6. **Table mixes 10-class and 12-class rows (I5).** ✅ Fixed. tab:final_comparison now 12-class only (Linux/CUDA); Vision rows report MBV3 instability per facts locked; TCN reduced to best run (2g); no 10-class rows remain.
7. **No source-disjoint / domain-shift evaluation (R2 #7).** ✅ DONE. MIP split proven source-disjoint (0 cross-partition sources) + 5-fold LOSO 94.06% ±0.98 INT8 (−0.85 pp, ns). Folded into §3 + §6 `sec:loso`.
8. **Positioning claim needs a qualifier (I8).** ✅ Fixed. Added "To our knowledge, " to line 273 of .tex.

## Experiments completed (Linux/CUDA, 3-seed unless noted)
- ✅ **Series 1** DS-CNN/InvRes family 1a–1n (authoritative tables below)
- ✅ **Series 2** TCN 2a–2h — best **2g (no-residual) 92.92% INT8**; 2c (wide) 91.06; 2a 88.84; all ≪ 1j
- ✅ **Series 3** MBV3Small-from-scratch w0.5/0.75/1.0 — **unstable** (see Facts locked)
- ✅ **Training ablation** 1j × {mixup,specaugment} × {80:10:10, 75:10:15, 70:15:15}, 12 runs
- ✅ **LOSO** 1j 5-fold source-disjoint, seed 42
- ✅ **Real on-device H7 latency/energy measurement** — completed 2026-08-27 campaign (see hardware characterization table above); gates B1/I6

---
# ✅ SUBMISSION-READY (2026-06-20, last updated 2026-06-20 11:35)
---
**All 8 reviewer items closed + ALL old dataset references removed + MatchBoxNet & YAMNet comparisons added.** Paper (21 pages, 560 KB PDF) compiled successfully with:
- Abstract: updated to 12-class numbers (mixup +0.56pp, 2D vs 1D +1.99pp)
- tab:training_ablation: now 12-class MyGardenBird (was historical 10-class); includes all 3 split ratios with results
- tab:tcn_ablation: 12-class Series 2 results (2g best at 92.92% INT8)
- tab:final_comparison: 12-class only (Linux/CUDA), MBV3 instability documented
- Latency: analytical (116 ms) vs. measured CPU proxy (7.08 ms) clearly labeled
- Calibration: unsupported claim removed
- Positioning: "To our knowledge" qualifier added
- Param count: standardized to 193,396
- **No references to 10-class or "historical" dataset remain in paper**
- All prose references (§2, §4, §6, §7) updated consistently to 12-class
- **NEW: MatchBoxNet transfer learning comparison (§6.2)** — domain-shift analysis showing MynaNet +14.9 pp advantage over GSC→birds transfer (1s→3s mismatch)
- **NEW: YAMNet transfer learning benchmark (§6.3)** — measured 65.97% vs MynaNet 94.91% (28.94 pp gap), validates domain-specific architecture over AudioSet transfer

## Before-submission checklist (all completed 2026-06-20)
1. **Latency/energy (B1/I6):** ✅ measured/relabeled. No fabricated 116 ms as fact.
2. **Fold Series 2 + Series 3 into the paper (I4/I7):** ✅ done.
3. **Abstract numbers (I1/I2):** ✅ mixup−specaugment → +0.56 pp (12-class); 2D−1D → +1.99 pp.
4. **Calibration claim (I3):** ✅ deleted unsupported claim.
5. **Separate 10-class vs 12-class table rows (I5):** ✅ done.
6. **Positioning qualifier (I8):** ✅ added.
7. **Param-count consistency (m1):** ✅ standardised to **193,396**.
8. **Verify figures render (m5):** ✅ confirmed.

---
# SERIES 1 -- 12-CLASS ABLATION (Linux/CUDA, RTX GPU)
---
## Series 1 — DS-CNN family (12-class mygardenbird)

Platform: Linux x86_64 · Split: 80:10:10 · mels=64 · dropout=0.05 · warmup=70 · mixup=0.2 · 3 seeds (42, 100, 786)

### TABLE 2: Per-seed results for Series 1 — Linux/CUDA

| Model | Description        | INT8 KB | Seed | FP32 % | INT8 % | Runtime | MCU  |
| ----- | ------------------ | ------- | ---- | ------ | ------ | ------- | ---- |
| 1a    | Baseline 2D CNN    | 1629.9  | 42   | 93.75  | 93.61  | 28m     | ✗†   |
| 1a    |                    |         | 100  | 92.92  | 93.19  | 27m     |      |
| 1a    |                    |         | 786  | 93.33  | 93.19  | 28m     |      |
| 1b    | DS-CNN             | 289.7   | 42   | 93.33  | 93.75  | 28m     | ✓    |
| 1b    |                    |         | 100  | 93.33  | 93.06  | 29m     |      |
| 1b    |                    |         | 786  | 92.22  | 92.36  | 29m     |      |
| 1c    | DS+SE              | 376.9   | 42   | 94.72  | 94.44  | 39m     | ✓    |
| 1c    |                    |         | 100  | 93.89  | 93.33  | 39m     |      |
| 1c    |                    |         | 786  | 92.64  | 93.06  | 21m     |      |
| 1d    | DS+Res             | 294.8   | 42   | 93.06  | 92.50  | 31m     | ✓    |
| 1d    |                    |         | 100  | 92.78  | 92.78  | 28m     |      |
| 1d    |                    |         | 786  | 93.89  | 94.03  | 37m     |      |
| 1e    | DS+SE+Res          | 377.2   | 42   | 94.86  | 94.44  | 40m     | ✓    |
| 1e    |                    |         | 100  | 93.75  | 93.75  | 40m     |      |
| 1e    |                    |         | 786  | 93.75  | 94.17  | 40m     |      |
| 1f    | DS+SE+Res+Wide     | 455.3   | 42   | 94.03  | 94.03  | 1h 20m  | ✓    |
| 1f    |                    |         | 100  | 94.03  | 93.89  | 1h 20m  |      |
| 1f    |                    |         | 786  | 93.33  | 92.92  | 1h 07m  |      |
| 1g    | DS+SE+Res+Att      | 371.8   | 42   | 94.31  | 93.89  | 31m     | ✗    |
| 1g    |                    |         | 100  | 93.89  | 94.03  | 25m     |      |
| 1g    |                    |         | 786  | 94.58  | 94.72  | 23m     |      |
| 1h    | DS+SE+Res+Att+Wide | 529.3   | 42   | 94.17  | 93.75  | 1h 21m  | ✗‡   |
| 1h    |                    |         | 100  | 94.72  | 94.58  | 1h 17m  |      |
| 1h    |                    |         | 786  | 93.19  | 93.33  | 46m     |      |
| 1i    | InvRes+SE          | 258.7   | 42   | 93.89  | 94.44  | 24m     | ✓    |
| 1i    |                    |         | 100  | 94.31  | 94.17  | 24m     |      |
| 1i    |                    |         | 786  | 93.47  | 93.47  | 20m     |      |
| 1j    | InvRes+HardSE+5×5DW| 267.1   | 42   | 94.03  | 94.31  | 52m     | ✓    |
| 1j    |                    |         | 100  | 95.14  | **95.42** | 53m  |      |
| 1j    |                    |         | 786  | 94.58  | 95.00  | 53m     |      |
| 1k    | InvRes+HardSE+5×5DW+Stack| 650.0‡‡| 42  | 93.06  | 92.92  | 20m  | ✗‡‡  |
| 1k    |                    |         | 100  | 93.61  | 93.75  | 26m     |      |
| 1k    |                    |         | 786  | 94.58  | 94.58  | 25m     |      |
| 1l    | InvRes+HardSE+5×5DW+HSwish| 269.3| 42  | 95.42  | 95.42  | 27m     | ✓    |
| 1l    |                    |         | 100  | 94.86  | 94.72  | 21m     |      |
| 1l    |                    |         | 786  | 93.75  | 93.89  | 14m     |      |
| 1m    | InvRes+OutSE       | 219.9   | 42   | 94.17  | 94.17  | 21m     | ✓    |
| 1m    |                    |         | 100  | 93.75  | 93.75  | 15m     |      |
| 1m    |                    |         | 786  | 95.00  | 95.14  | 25m     |      |
| 1n    | EfficientNetB0 pt  | 5126.6  | 42   | 94.58  | 90.28†††     | 54m  | ✗†††|
| 1n    |                    |         | 100  | 96.11  | 92.92†††     | 1h 12m |     |
| 1n    |                    |         | 786  | 95.56  | 91.53†††     | 58m  |      |


### TABLE 3: Summary (n=3 seeds) for Series 1 — Linux/CUDA only

| Model | Description        | INT8 KB | FP32 ±sd         | INT8 ±sd         | Runtime | Δ prev MCU | MCU  |
| ----- | ------------------ | ------- | ---------------- | ---------------- | ------- | ---------- | ---- |
| 1a    | Baseline 2D CNN    | 1629.9  | 93.33 ± 0.34     | 93.33 ± 0.20     | 28m     | baseline   | ✗†   |
| 1b*   | DS-CNN             | 289.7   | 92.96 ± 0.52     | 93.06 ± 0.57     | 29m     | −0.27      | ✓    |
| 1c    | DS+SE              | 376.9   | 93.75 ± 0.85     | 93.61 ± 0.60     | 33m     | +0.55      | ✓    |
| 1d    | DS+Res             | 294.8   | 93.24 ± 0.47     | 93.10 ± 0.67     | 32m     | −0.51      | ✓    |
| 1e*   | DS+SE+Res          | 377.2   | 94.12 ± 0.52     | **94.12** ± 0.28 | 40m     | +1.02      | ✓    |
| 1f    | DS+SE+Res+Wide     | 455.3   | 93.80 ± 0.33     | 93.61 ± 0.49     | 1h 16m  | −0.51      | ✓    |
| 1g    | DS+SE+Res+Att      | 371.8   | 94.26 ± 0.28     | 94.21 ± 0.36     | 26m     | —          | ✗    |
| 1h    | DS+SE+Res+Att+Wide | 529.3   | 94.03 ± 0.63     | 93.89 ± 0.52     | 1h 08m  | —          | ✗‡   |
| 1i    | InvRes+SE          | 258.7   | 93.89 ± 0.34     | 94.03 ± 0.41     | 23m     | +0.42      | ✓    |
| 1j*   | InvRes+HardSE+5×5DW| 267.1   | 94.58 ± 0.55     | **94.91** ± 0.56 | 52m     | +0.88      | ✓    |
| 1k    | InvRes+HardSE+5×5DW+Stack| 650.0‡‡| 93.75 ± 0.63| 93.75 ± 0.69     | 24m     | —          | ✗‡‡  |
| 1l    | InvRes+HardSE+5×5DW+HSwish| 269.3| 94.68 ± 0.69| **94.68** ± 0.62 | 21m     | −0.23      | ✓    |
| 1m    | InvRes+OutSE       | 219.9   | 94.31 ± 0.64     | 94.35 ± 0.71     | 21m     | —         | ✓    |
| 1n    | EfficientNetB0 pt  | 5126.6  | **95.42** ± 0.63 | 91.58††† ± 1.08  | 1h 01m  | —          | ✗††† |


> † 1a: 1629.9 KB — 3× over H7 512 KB flash limit
> ‡ 1h: 529.3 KB — exceeds H7 512 KB limit; BATCH_MATMUL also unsupported
> ‡‡ 1k: 488 KB params but TFLite INT8 file = 650 KB (TFLite buffer overhead) — exceeds H7 512 KB flash; needs size reduction
> ††† 1n: EfficientNetB0 pretrained (ImageNet) — 5126 KB INT8 (~10× H7 limit); NOT MCU-deployable. Stage9 pipeline: mel→dB→p2/p98→efficientnet.preprocess_input. FP32 **95.42%** = dataset ceiling (+0.5 pp above 1j FP32). INT8 91.58% — **3.3 pp below 1j INT8 (94.91%)** — swish activations lose ~3.8 pp to quantization. Our 267KB custom model beats 5MB pretrained network post-quantization.
> MCU ✓ = TFLite Micro compatible (Portenta H7); ✗ = BATCH_MATMUL unsupported or exceeds flash
> Δ = INT8 delta vs 1a baseline (1a→1b→1c→1d→1e→1f→1i→1j chain); 1l Δ vs 1j
> Last updated: 2026-05-13 (1n Stage9 pipeline: 3 seeds Linux done; FP32 95.42% ceiling confirmed)

### Key findings (Linux/CUDA, 3-seed)

- **Best MCU model: 1j** (InvRes+HardSE+5×5DW) — **94.91% INT8**, 267.1 KB, 52m
- **1l (InvRes+HardSE+5×5DW+HSwish)**: 94.68% INT8 — −0.23 pp vs 1j; hard-swish alone didn't help
- **Best compact MCU: 1i** (InvRes+SE) — 94.03% INT8, 258.7 KB, 23m — smallest + fastest
- **Best DS-CNN MCU: 1e** (DS+SE+Res) — 94.12% INT8, 377.2 KB — most consistent DS-CNN
- **1k (InvRes+HardSE+5×5DW+Stack)**: best config 93.75% INT8, but TFLite 650 KB exceeds H7 512 KB limit
- **1f confirms width adds nothing** without attention — 93.61% INT8, equal to 1c
- **Attention ceiling (1g)**: 94.21% INT8 — only +0.6 pp over 1e, not H7 deployable
- **1h underperforms 1g**: wider attention model doesn't help on this task
- **1n (EfficientNetB0 pretrained)**: FP32 **95.42%** = dataset ceiling (+0.5 pp over 1j); INT8 91.58% — swish activations lose ~3.8 pp to quantization; 267 KB 1j beats 5 MB pretrained network post-INT8


---
# Architecture Summary
---

## TABLE 6: Architecture Summary

| Model | Key difference                                    | INT8 KB | INT8 % (Linux)                          | MCU           | Source                          |
| ----- | ------------------------------------------------- | ------- | ---------------------------------------- | ------------- | -------------------------------- |
| 1a    | Baseline 2D CNN                                   | 1629.9  | 93.33                                   | ✗†            | custom baseline                 |
| 1b    | DS-CNN (no SE, no residual)                       | 289.7   | 93.06                                   | ✓             | MobileNetV1 DS-CNN              |
| 1c    | + SE block                                        | 376.9   | 93.61                                   | ✓             | + SENet (Hu 2018)               |
| 1d    | + Residual only                                   | 294.8   | 93.10                                   | ✓             | + ResNet skip (He 2016)         |
| 1e    | + SE + Residual                                   | 377.2   | **94.12**                               | ✓             | + SENet + ResNet                |
| 1f    | + wider channels, no attention                    | 455.3   | 93.61                                   | ✓             | channel width scaling           |
| 1g    | + Multi-Head Self-Attention                       | 371.8   | 94.21                                   | ✗             | Transformer (Vaswani 2017/PSLA) |
| 1h    | 1g + wider channels                               | 529.3   | 93.89                                   | ✗‡            | Transformer + width             |
| 1i    | InvRes+SE (inverted residual, channel SE)         | 258.7   | **94.03**                               | ✓             | MobileNetV2 (Sandler 2018)      |
| 1j    | InvRes+HardSE+5×5DW (hard-sigmoid SE, 5×5 dw)    | 267.1   | **94.91**                               | ✓             | MobileNetV3 (Howard 2019)       |
| 1k    | InvRes+HardSE+5×5DW+Stack (stacked res, blk5)    | 650.0†† | 93.75–94.44 (L)                         | ✗††           | MobileNetV3 variant             |
| 1l    | InvRes+HardSE+5×5DW+HSwish (hard-swish blks 3–4) | 269.3   | 94.68                                   | ✓             | MobileNetV3 hard-swish          |
| 1m    | InvRes+OutSE (output-channel SE, se_ratio=0.25)   | 219.9   | 94.35                                   | ✓             | EfficientNet SE (Tan 2019)      |
| 1n    | EfficientNetB0 pretrained                         | 5126.6  | FP32 **95.42** (ceiling); INT8 91.58††† | ✗†††          | EfficientNetB0 (Tan 2019)       |
| 3b–3d | MBV3Small native (64–80 mel)                      | ~1998   | ~81                                     | ✗ (4× over)   | MobileNetV3 Small               |
| 3e–3f | MBV3Small width×0.75                              | ~1270   | ~77–78                                  | ✗ (2.5× over) | MobileNetV3 Small ×0.75         |

>- Best H7-deployable: **1j** (94.91% INT8, 267 KB) — new best; **1i** (94.03% INT8, 259 KB — compact+fast); **1e** (94.12% INT8, 377 KB — best DS-CNN)
>- **1l**: 94.68% INT8 (Linux) — hard-swish alone −0.23 pp vs 1j; macOS pending
>- **1k**: 93.75–94.44% INT8 (Linux, augmentation-dependent) — TFLite 650 KB over H7 limit
>- **1n**: EfficientNetB0 pretrained (Stage9 pipeline) — FP32 **95.42%** dataset ceiling (+0.5 pp over 1j); INT8 91.58% (3.3 pp below 1j INT8 due to swish); 5127 KB; NOT MCU-deployable
>- 1f: width alone adds nothing without attention · 1g/1h: attention ceiling ~94.2%, not H7-deployable
>- No MBV3Small variant fits H7 512 KB — smallest is width×0.75 at ~1270 KB
>- †† 1k TFLite INT8 = 650 KB (buffer overhead despite 488 KB param count) — ✗ H7 flash
>- ††† 1n TFLite INT8 = 5127 KB (~10× H7 limit); swish activations cause INT8 degradation (91.58% vs 95.42% FP32)
>- 2-series: TCN variants · 3-series: MobileNet family · 4-series: archival

---
# SCRIPTS
---

## Scripts — Series 1 (DS-CNN family, 12-class mygardenbird)
Results → `results_mygardenbird_1_{platform}/`. TCN scripts moved to `../tcn/`; MobileNet/SqueezeNet to `../mobilenet-inspired/`.
- `1a_baseline_2dcnn.py` — trains 1a (Baseline 2D CNN)
- `1b_baseline_dscnn.py` — trains 1b (DS-CNN)
- `1c_dscnn_se.py` — trains 1c (DS+SE, no residual)
- `1d_dscnn_res.py` — trains 1d (DS+Res, no SE)
- `1e_dscnn_se_res.py` — trains 1e (DS+SE+Res, best DS-CNN MCU model)
- `1f_dscnn_se_res_wide.py` — trains 1f (DS+SE+Res+Wide)
- `1g_dscnn_se_res_att.py` — trains 1g (DS+SE+Res+Att, not H7-deployable)
- `1h_dscnn_se_res_att_wide.py` — trains 1h (DS+SE+Res+Att+Wide, not H7-deployable)
- `1i_mbv2_se.py` — trains 1i (InvRes+SE: inverted residual + channel SE, MCU compatible)
- `1j_mbv3_se.py` — trains 1j (InvRes+HardSE+5×5DW: hard-sigmoid SE + 5×5 DW, MCU compatible, best overall)
- `1k_mbv3_se_v2.py` — trains 1k (InvRes+HardSE+5×5DW+Stack: stacked residuals, 5th block; ~488 KB INT8)
- `1l_mbv3_se_hs.py` — trains 1l (InvRes+HardSE+5×5DW+HSwish: hard-swish in blks 3–4; ~270 KB INT8)
- `1m_efficientnet_se.py` — trains 1m (InvRes+OutSE: EfficientNet-style SE on output channels, se_ratio=0.25; ~220 KB INT8)
- `1n_efficientnetb0.py` — trains 1n (EfficientNetB0 pretrained: Stage9 pipeline, n_mels=224; FP32 95.42% ceiling, INT8 91.58%, NOT MCU-deployable, 5127 KB INT8)
- `1o_mbv3_matchbox.py` — trains 1o (1j shrunk with MatchboxNet features: FCN epilogue [no Dense-128], DW(1×17) time conv + Conv1×1(128), block 4 capped at 64ch; 120,500 params, 193.7 KB INT8, ops verified H7-safe)
- `1p_wrennet_adaptivefreq.py` — trains 1p (WrenNet-inspired learnable frequency warping: parametric sigmoid-weighted FFT→64-bin mapping [Ciapponi et al., ICASSP 2026] + 1j blocks 1-4 + 1o MatchboxNet epilogue; ~200 KB INT8 est., H7-safe ops; replaces fixed mel-scale with learnable breakpoint/transition-width adaptive mapping)
- `run_seabird12_ablation.sh` — runs all experiments (1a–1p); supports per-model filter (1a, 1b, …, 1p)
- `run_variants_1p_1j_1o.sh` — runs focused comparison: 1j (baseline) vs 1o (compact) vs 1p (adaptive); all 3 seeds, identical hyperparams
- `compare_variants_1p_1j_1o.py` — parses results from 1p/1j/1o runs; produces summary CSV/MD/analysis with size-accuracy tradeoff recommendations
- `run_mels_1c_1i.sh` — mel sweep: 1c+1i × n_mels ∈ {80,96} × 3 seeds
- `run_nmels_ablation.sh` — broader mel sweep: MCU models 1b–1e × {80,96} × 3 seeds
- `update_ablation_results.py` — parses results and updates this file

## Deploy Directory — Deployment Manual Reference

The ARGUS Deployment Manual (Ch 4 and Ch 5) references `deploy/` for all end-user
training and firmware conversion. The following are already present:

| Script / File | Purpose |
|---------------|---------|
| `deploy/train.py` | Train MynaNet (1j locked config; `--flat_dir`, `--splits_csv`) |
| `deploy/convert_xxd.sh` | INT8 TFLite → `alignas(8)` C array + header |
| `deploy/mynanet_int8.tflite` | Pre-trained model (267 KB, 94.91% accuracy) |

**Manual-documented invocation (Ch 4):**
```bash
python deploy/train.py \
    --flat_dir   /path/to/mygardenbird16khz \
    --splits_csv /path/to/metadata16khz/splits_mip_80_10_10.csv \
    --random_seed 42
```

**Manual-documented invocation (Ch 5):**
```bash
bash deploy/convert_xxd.sh \
    deploy/mynanet_int8.tflite \
    src/mynanet_model_data \
    g_mynanet_model_data
```

---

## 2026-12-08 — Canonical 1o set finalised (15sp) and paper regenerated
- Canonical 1o dirs: s42/s100 `_rerun20261206` (CPU-trained), s786/s7/s2020 `_rerun20261207` (GPU). All have .keras + INT8.
- INT8 per seed (42/100/786/7/2020): 92.15/92.61/92.61/92.84/93.42 = **92.73 ± 0.46**; FP32 92.26/92.49/92.73/92.49/93.53 = 92.70 ± 0.49.
- Significance (bootstrap CI, exact p): 1o−1l −0.51 (−1.48,+0.46) p=.50; 1o−1j +0.23 p=.69; 1o−1m +0.51 (+0.02,+0.97) p=.25; 1o−1i +0.97 (+0.05,+1.90) p=.19; 1o−1e +0.30 p=.50; 1q−1o −0.58 (−1.27,+0.09) p=.375.
- LOSO Δ 1o: −0.93. Per-class macro-F1 0.925 ± 0.005 (min Pied Fantail 0.817). SNR error by tercile 10.1/9.0/2.8%.
- OSR (5 seeds, FP32+INT8): tier1 Mahalanobis 0.988 ± 0.004; tier2 entropy 0.785 ± 0.006; per-seed INT8−FP32 ΔAUROC in [−0.007, +0.003].
- Mel sweep (5 seeds, GPU, INT8): M=48 92.84 ± 0.37, M=64 92.73 ± 0.46, M=80 93.40 ± 0.56 (80 vs 64: +0.67, p=.125). Same 193.8 KB model.
- Pending: GPU reruns of 1o s42/s100 (tag rerun20261208gpu, `develop/run_1o_rerun_s42_s100_gpu_when_free.sh`, waits for idle GPU) to make the set all-GPU.

## 2026-12-08 — H7 15sp hardware benchmarks (Portenta H7, INA219, canonical seed 42)
- 1o 64x184 (SDRAM arena 778,292 B): mel 38.4 ms, infer 1622.1 ± 0.2 ms, end-to-end 1660.5 ms (n=41); 1186 mW, 1.97 J/inference (n=11). Firmware image 626,840 B. MACs 56.7 M (counted from INT8 graph).
- 1q 16x184 (internal SRAM arena 208 KB): mel 29.5 ms, infer 262.4 ± 0.4 ms, end-to-end 291.8 ms (n=44); 1149 mW, 0.335 J. MACs 14.2 M.
- Earlier 1o run (30 cycles) had power 0 mW: shunt bypassed at the time; INA219 verified OK with argus/ina219_diag (≈218 mA, ≈1075 mW idle loop).
- Paper's old MAC figure 235,016 for 1o was wrong; replaced. Logs: argus/h7_bench_1o15_sdram/serial_20261208*.txt, argus/h7_bench_1q15/serial_20261208.txt.

## 2026-12-08 — OSR tier 2 rebuilt without ND-licensed sources
- 274/1,200 original tier-2 clips (23%) came from CC BY-NC-ND recordings. Rebuilt: first 75 non-ND clips per species (all CC BY-NC-SA), 1,200 clips / 302 recordings, median SNR 14.6 dB. Script: `osr/osr_15sp.py OUT --exclude-nd`; output `~/mynanet_results/osr_15sp_nond/`.
- Tier 2 INT8 (5 seeds): entropy 0.793 ± 0.007 (FPR95 0.703), MSP 0.792 ± 0.006, Mahalanobis 0.699 ± 0.020. Tier 1 unchanged (Mahalanobis 0.988 ± 0.004). INT8−FP32 per-seed ΔAUROC in [−0.007, +0.003].
- Paper no longer names SEA-BIRD30; unseen set described on its own terms (species list in appendix S6).
- UPDATE same day: Olive-backed Sunbird dropped from tier 2 (now Ornate Sunbird in current taxonomy = trained class; 10/17 of its sources were MyGardenBird Ornate Sunbird sources). Tier 2 = 15 species, 1,125 clips, 285 recordings, no source overlap with MyGardenBird. INT8: entropy 0.816 ± 0.010 (FPR95 0.687), MSP 0.815 ± 0.009, Mahalanobis 0.710 ± 0.018. Superseded 16-species outputs in `osr_15sp_nond/old_16sp/`.

---
# 🔒 ALL-GPU CANONICAL SET (2026-12-10) — supersedes every CPU-trained number above
User request 2026-12-09: "replace all CPU numbers with GPU". Queue `develop/run_all_cpu_to_gpu_20261209.sh`,
65 runs, all exit=0, outputs in `~/mynanet_results/gpu_rerun_20261209/` (summary `gpu_canonical.json`,
tests `significance.json`, per-class `perclass.txt`). Old CPU dirs left untouched.
INT8 per seed 42/100/786/7/2020 (FP32 mean ± sd / INT8 mean ± sd):
- 1o (s42/s100 `_rerun20261208gpu`, others `_rerun20261207`): 91.57/92.49/92.61/92.84/93.42 → FP32 92.54±0.74 / **INT8 92.59±0.67**
- 1q-16mel (`_gpu20261209`): 93.42/92.38/92.73/91.69/91.69 → 92.36±0.83 / **92.38±0.73**
- 1o@64x300 (`_gpu20261209`): 92.03/92.96/92.49/93.53/91.34 → 92.56±0.90 / **92.47±0.84**
- 5a 83.83±2.60 | 5b 83.81±0.80 | 5c **88.64±1.29** (best peer) | 5d 85.73±1.45 → MynaNet margin 4.0–8.8 pp
- MBv2 w0.5/0.75/1.0 INT8 80.97±2.32 / 87.81±1.18 / 87.53±2.32 (FP32 81.48/87.60/87.57)
- MBv3 w0.75/1.0 FP32 76.19±0.49 / 74.71±0.81; INT8 40.00±1.41 / 44.41±0.50
- YAMNet linear 47.25±1.54, MLP 53.60±1.25 (logreg 58.43 unchanged, sklearn deterministic)
- 1j GPU repeat (`rerun_1j_20261208/`): 93.07/93.19/91.69/91.22/91.22 = 92.08 — NOT used; original 1j was already GPU (92.49).
10-seed (+ seeds 11/21/31/41/51, GPU, `logs_10seed_ext/`): 1l 93.16±0.63, 1q 92.76±0.68, 1o 92.49±0.63, 1m 92.39±0.61.
Exact paired tests n=10: 1l−1o +0.67 p=.072; 1o−1m +0.10 p=.715; 1q−1o +0.27 p=.459; 1q−1l −0.40 p=.107; 1q−1m +0.37 p=.191; **1l−1m +0.77 p=.031**.
n=5 (1o GPU set): 1o−1l −0.65 p=.44; 1o−1j +0.09 p=1.0; 1o−1m +0.37 p=.50; 1o−1i +0.83 p=.375; 1o−1e +0.16 p=.875; 1q−1o −0.20 p=.94.
Mel sweep vs new M=64: M48 +0.25 p=.44; M80 +0.81 (CI +0.30,+1.32) p=.0625 (all 5 seeds up).
Per-class: macro-F1 0.924±0.007; SNR terciles err 9.9/9.5/2.8%. LOSO Δ: 1o −0.79, 1q −1.44.
Paper `mynanet_acm_tecs.tex` fully updated 2026-12-10 (backup: scratchpad tecs_backup_pre_gpuall.tex).

### OSR on all-GPU 1o set (2026-12-10, ~/mynanet_results/osr_15sp_nond, tier2 without ND sources)
INT8 mean±sd, 5 seeds. Tier1 (non-bird): Mahalanobis AUROC 0.984±0.008, FPR95 0.072±0.046; entropy 0.943±0.017.
Tier2 (unseen species): entropy AUROC 0.813±0.015 (FPR95 0.728), MSP 0.812, energy 0.802 (best FPR95 0.723), Mahalanobis 0.705±0.023.
Paired INT8−FP32 AUROC per seed: −0.007 to +0.003. Folded into tab:osr, tab:s6_osr, tab:s6_quant_osr.

## WrenNet benchmark (15sp, all-GPU, 5 seeds 42/100/786/7/2020) — 2026-12-10
Authors' code (github.com/wren-framework/wrennet @ bc185664), `benchmarks/5e_wrennet.py` + `5e_wrennet_int8.py`.
Fixes: f_min=150 Hz (model passes 0 → NaN); per-clip dB clipping (torchaudio top_db clips per batch otherwise).
INT8: ORT static QDQ, per-tensor, GRU unrolled (exact match to PyTorch), calib 200 val clips. 53,906 params, ~52.6 KB INT8.

| Recipe | FP32 | INT8 | INT8 macro-F1 |
|---|---|---|---|
| A: authors' config, 50 ep | 83.95 ± 1.15 | 83.86 ± 1.41 | 83.19 ± 1.85 |
| B: 90 ep, mixup 0.2 | 86.72 ± 1.63 | 85.80 ± 0.57 | 85.44 ± 0.68 |

Per-seed INT8 A: 84.41/83.26/84.41/85.45/81.76; B: 86.03/85.10/85.80/85.45/86.61 (s42/100/786/7/2020).
Every seed below every 1o/1q seed → paired exact sign-flip p = 0.0625 (minimum for n=5). Gap: 1o −6.79 pp, 1q −6.58 pp vs B.

## 1r — 1o width-scaled (WrenNet-size Pareto test), 15sp, GPU, 5 seeds — 2026-12-11
`develop/1r_mynanet_width.py` (--width; channels ×w rounded to 8; stem fixed 32 — cuDNN deterministic DW-backprop
fails at 16 ch). 1o recipe (warm70 ft20 mixup0.2 drop0.05, 64×184). Logs `~/mynanet_results/develop/logs_1r_width/`.
INT8 per seed 42/100/786/7/2020:

| width | params | .tflite | FP32 | INT8 | per-seed INT8 |
|---|---|---|---|---|---|
| 0.4 | 24,095 | 68.3 KB | 91.66 ± 0.47 | **91.66 ± 0.53** | 91.80/91.11/91.11/92.03/92.26 |
| 0.6 | 57,511 | 113.8 KB | 92.21 ± 0.76 | **92.24 ± 0.70** | 91.34/92.73/91.80/93.07/92.26 |
| 0.75 | 68,655 | 130.0 KB | 92.10 ± 0.71 | **92.17 ± 0.75** | 92.26/92.15/93.30/91.92/91.22 |

Paired vs WrenNet recipe B (53,906 params, 85.80): +5.86 / +6.44 / +6.37 pp, all seeds, p = .0625 each.
Paired vs 1o (92.59): −0.92 (p=.125) / −0.35 (p=.44) / −0.42 (p=.56) — not significant.
→ 1r-w0.4 (0.45× WrenNet's params) dominates WrenNet; MynaNet holds the whole Pareto front.

## 1s — 1o + WrenNet attention pooling, 15sp, GPU, 5 seeds — 2026-12-11
`develop/1s_mynanet_attnpool.py` (1×1 conv score → softmax over all cells → weighted SUM; batch-1 conversion,
TFLM ops CONV_2D/DW/FC/MAXPOOL/MEAN/MUL/RESHAPE/SOFTMAX/SUM). 121,016 params, 194.5 KB.
INT8 92.61/90.99/93.30/90.88/93.53 = **92.26 ± 1.26** (FP32 92.17 ± 1.08). vs 1o −0.32 pp, p = .625 → not adopted.
Paper updated 2026-12-12: tab:fiveseed (1r, 1s, WrenNet 5e rows), §ablation probe paragraph, Pareto fig now on
parameter axis (front = 1r×0.4 → 1r×0.6 → 1o), contributions, related work, comparison section.

## 1t / 1u — arena-reduction probes at 64 mel, 15sp, GPU, 5 seeds — 2026-12-13
`develop/1t_mynanet_stride.py` (`--tail1d` → 1u), `run_1tu_gpu.sh`, logs `~/mynanet_results/develop/logs_1tu/`. 1o recipe.
1o's arena peak is block 1 (2 × 64×184×32 INT8, 737 KB tensor-pair estimate vs 760 KB measured).
1t = stride-2 stem + pool1 (120,887 params, 192.8 KB); 1u = 1t + 1-D tail (freq folded to channels after block 3;
124,535 params, 198.7 KB, adds TRANSPOSE). Estimated peak 185 KB for both — NOT yet board-measured.
INT8 per seed 42/100/786/7/2020:
- 1t: 90.53/92.15/91.92/91.11/91.57 = **91.46 ± 0.65**; vs 1o −1.13 (all 5 seeds lower, p=.0625); vs 1q −0.93 (p=.0625)
- 1u: 92.96/92.03/92.73/92.96/87.64 = **91.66 ± 2.28**; vs 1o −0.92 (p=.75); vs 1q −0.72 (p=.63).
  s2020 early-stopped at warmup epoch 28 (best epoch 13) → 87.64; other four seeds mean 92.67. Kept (same protocol as all runs).

### 1u 10-seed extension (2026-12-15, GPU, seeds 11/21/31/41/51, `run_1u_ext_gpu.sh`, log `logs_1tu/queue_1u_ext.log`)
1u INT8 per seed 11/21/31/41/51: 93.76/91.11/91.34/91.80/91.34 (FP32 93.88/90.65/91.45/92.15/91.34) → 91.87±1.09.
10-seed 1u: **91.77±1.69** (excl. seed 2020: 92.23±0.92, n=9). No new pathological early stop (warmup stops at epochs 47–64; seed 2020's epoch-28 stop is the only one).
Same-seed refs (11–51): 1o 91.92/92.61/91.80/92.26/93.42; 1q 93.42/93.65/92.73/93.07/92.84.
Exact paired sign-flip n=10: 1u−1o −0.73 p=.348 (1u higher on 4/10); **1u−1q −1.00 p=.055** (1u higher on 2/10).
Conclusion: the 1-D tail does not recover 1o accuracy at the reduced (est. 185 KB) arena; 1q-16mel remains the better SRAM-fitting model.

# 🔒 1o @ 16 mel, global normalisation — review major 6 (completed 2026-12-18)
`develop/run_1o_mels16_gpu.sh` (`1o_fcn_epilogue.py --n_mels 16`, 1o recipe and front end, global 2/98-pct norm, GPU).
Logs `~/mynanet_results/develop/logs_1o_mels16/`.
INT8 per seed 42/100/786/7/2020: 93.30 / 92.26 / 92.84 / 92.61 / 93.65 → **92.93 ± 0.55** (FP32 92.79).
Paired (exact sign-flip): vs 1q-16mel GPU (92.38) +0.55 pp, 3/5 seeds, p = .44; vs 1o@64 GPU (92.59) +0.35 pp, 3/5, p = .69.
→ 16 mel costs nothing against 64 mel; 1q's per-clip min-max normalisation is not better than global, possibly slightly worse (n.s.).
Board (h7_arena_sweep, SRAM arena, seed 42): arena 213,044 B (= 1q), input [1,16,184,1], 314.3 ms in that sketch (= 1q's 314.5 there).
Not in the paper yet.
