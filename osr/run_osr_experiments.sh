#!/usr/bin/env bash
# Master driver for the MynaNet open-set / OOD study (E1-E4).
#
# Assumes run_osr_retrain.sh has already regenerated model_fp32.keras and
# model_int8.tflite for the seeds you want. Runs E1 (post-hoc OSR), E2
# (quantisation x OOD), E3 (operating points) and E4 (cascade) over each
# seed, then aggregates across seeds.
#
# Set the OOD data paths below, or export them before calling.
#
# Usage:
#   bash run_osr_experiments.sh                    # all canonical seeds
#   bash run_osr_experiments.sh 42                 # single seed
#   OOD_BREADTH_DIR=/path/to/27species bash run_osr_experiments.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv}"
# NOT develop/results_mygardenbird_1_linux -- that tree holds 1n_wrennet_*
# runs only, zero 1o_* dirs. The canonical 1o runs (including the ones this
# script globs for by seed) live directly under mynanet/results_mygardenbird_1_linux/.
# Confirmed by filesystem inspection 2026-08-14 after the old default caused
# run_osr_retrain.sh's seed-42 output to be missed entirely on the first pass.
RESULTS_ROOT="${RESULTS_ROOT:-$SCRIPT_DIR/../results_mygardenbird_1_linux}"

# --- OOD tiers -------------------------------------------------------
# tier-2: the two MyGardenBird-Plus species (Common Myna, Zebra Dove).
#         Point at the dir holding those two class subdirs ONLY -- if you
#         merged Plus into the core 14-species folder, make a dir with just
#         the two addendum species, or the "unknown" set is contaminated.
OOD_SPECIES_DIR="${OOD_SPECIES_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbirdplus16khz}"
# tier-1: SEABAD non-bird negatives (flat dir of 3 s 16 kHz .wav).
OOD_NONBIRD_DIR="${OOD_NONBIRD_DIR:-}"
# tier-3: the 27-species reduced-count pool (class subdirs). Optional.
OOD_BREADTH_DIR="${OOD_BREADTH_DIR:-}"

if [[ $# -gt 0 ]]; then
    SEEDS=("$@")
else
    SEEDS=(42 100 786 7 2020)
fi

OOD_ARGS=()
[[ -n "$OOD_SPECIES_DIR" && -d "$OOD_SPECIES_DIR" ]] && \
    OOD_ARGS+=(--ood_species_dir "$OOD_SPECIES_DIR")
[[ -n "$OOD_NONBIRD_DIR" && -d "$OOD_NONBIRD_DIR" ]] && \
    OOD_ARGS+=(--ood_nonbird_dir "$OOD_NONBIRD_DIR")
[[ -n "$OOD_BREADTH_DIR" && -d "$OOD_BREADTH_DIR" ]] && \
    OOD_ARGS+=(--ood_breadth_dir "$OOD_BREADTH_DIR")

if [[ ${#OOD_ARGS[@]} -eq 0 ]]; then
    echo "ERROR: no OOD tier directory found. Set at least one of" >&2
    echo "  OOD_SPECIES_DIR / OOD_NONBIRD_DIR / OOD_BREADTH_DIR" >&2
    exit 1
fi

echo "=========================================================="
echo " MynaNet OSR/OOD study"
echo " seeds: ${SEEDS[*]}"
echo " tiers: ${OOD_ARGS[*]}"
echo "=========================================================="

for seed in "${SEEDS[@]}"; do
    RUN_DIR=$(ls -d "$RESULTS_ROOT"/1o_mbv3_matchbox_mels64_drop05_rand${seed}_*split80[:_]10[:_]10_linux 2>/dev/null | head -1 || true)
    if [[ -z "$RUN_DIR" ]]; then
        echo "WARN: no run dir for seed $seed under $RESULTS_ROOT -- skipping" >&2
        continue
    fi
    if [[ ! -f "$RUN_DIR/model_fp32.keras" ]]; then
        echo "WARN: $RUN_DIR has no model_fp32.keras -- run run_osr_retrain.sh $seed" >&2
        continue
    fi

    echo ""
    echo "############ seed $seed ############"
    echo "run_dir: $RUN_DIR"

    echo "--- E1: post-hoc OSR ---"
    conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/e1_osr_posthoc.py" \
        --run_dir "$RUN_DIR" --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        "${OOD_ARGS[@]}"

    echo "--- E2: quantisation x OOD ---"
    if [[ -f "$RUN_DIR/model_int8.tflite" ]]; then
        conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/e2_quant_osr.py" \
            --run_dir "$RUN_DIR" --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
            "${OOD_ARGS[@]}"
    else
        echo "  skip: no model_int8.tflite"
    fi

    echo "--- E3: operating points ---"
    for s in energy msp; do
        conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/e3_threshold_ops.py" \
            --run_dir "$RUN_DIR" --score "$s" || true
    done

    echo "--- E4: cascade comparison ---"
    conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/e4_cascade.py" \
        --run_dir "$RUN_DIR" || true
done

echo ""
echo "--- aggregating across seeds ---"
conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/aggregate_osr.py" \
    --results_root "$RESULTS_ROOT" --seeds "${SEEDS[@]}"

echo ""
echo "=========================================================="
echo " done. LaTeX tables written by aggregate_osr.py:"
echo "   $SCRIPT_DIR/osr_summary.tex"
echo "=========================================================="
