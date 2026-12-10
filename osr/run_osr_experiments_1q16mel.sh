#!/usr/bin/env bash
# OSR/OOD study for MynaNet 1q (16-mel front end), adapted from
# run_osr_experiments.sh (1o's original driver). Same OOD tiers, same
# flat_dir/splits_csv, same E1-E4 pipeline -- only RESULTS_ROOT, the run-dir
# glob (1q's naming convention), and n_mels (16, not 64) differ.
#
# Launched 2026-08-27 per user request: 1q-16mel is now the flagship
# deployment variant and needs the same OSR/LOSO robustness checks as 1o.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv}"
RESULTS_ROOT="${RESULTS_ROOT:-$SCRIPT_DIR/../develop/results_mygardenbird_1q_linux}"
N_MELS=16

OOD_SPECIES_DIR="${OOD_SPECIES_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbirdplus16khz}"
OOD_NONBIRD_DIR="${OOD_NONBIRD_DIR:-/Volumes/Evo/seabad/negative}"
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
    echo "ERROR: no OOD tier directory found." >&2
    exit 1
fi

echo "=========================================================="
echo " MynaNet 1q (16-mel) OSR/OOD study"
echo " seeds: ${SEEDS[*]}"
echo " tiers: ${OOD_ARGS[*]}"
echo " results_root: $RESULTS_ROOT"
echo "=========================================================="

for seed in "${SEEDS[@]}"; do
    RUN_DIR=$(ls -d "$RESULTS_ROOT"/1q_mynanet16x184_12sp_mels16_drop05_rand${seed}_*split80[:_]10[:_]10_linux 2>/dev/null | head -1 || true)
    if [[ -z "$RUN_DIR" ]]; then
        echo "WARN: no run dir for seed $seed under $RESULTS_ROOT -- skipping" >&2
        continue
    fi
    if [[ ! -f "$RUN_DIR/model_fp32.keras" ]]; then
        echo "WARN: $RUN_DIR has no model_fp32.keras -- skipping" >&2
        continue
    fi

    echo ""
    echo "############ seed $seed ############"
    echo "run_dir: $RUN_DIR"

    echo "--- E1: post-hoc OSR (1q feature path) ---"
    conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/e1_osr_posthoc_1q.py" \
        --run_dir "$RUN_DIR" --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --n_mels "$N_MELS" "${OOD_ARGS[@]}"

    echo "--- E2: quantisation x OOD (1q feature path) ---"
    if [[ -f "$RUN_DIR/model_int8.tflite" ]]; then
        conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/e2_quant_osr_1q.py" \
            --run_dir "$RUN_DIR" --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
            --n_mels "$N_MELS" "${OOD_ARGS[@]}"
    else
        echo "  skip: no model_int8.tflite"
    fi
done

echo ""
echo "--- aggregating across seeds ---"
conda run -n "$CONDA_ENV" --no-capture-output python3 "$SCRIPT_DIR/aggregate_osr.py" \
    --results_root "$RESULTS_ROOT" --seeds "${SEEDS[@]}" \
    --run_glob "1q_mynanet16x184_12sp_mels16_drop05_rand{seed}_*split80[:_]10[:_]10_linux" \
    --out_prefix "osr_summary_1q16mel"

echo ""
echo "=========================================================="
echo " done."
echo "=========================================================="
