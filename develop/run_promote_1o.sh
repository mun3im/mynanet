#!/usr/bin/env bash
# Promotion runner for model 1o (MBV3-Matchbox) — brings 1o up to the same
# evidence depth as 1j before swapping it in as the adopted MynaNet
# architecture. See ../../Paper4_MynaNet_TECS/PROMOTE_1O_EXPERIMENTS.md
# for the full rationale and post-run paper-editing steps.
#
# Two independent stages:
#   seeds — 1o at seeds 7, 2020 (extends 1o to n=5, matching 1j/1e/1i/1l/1m)
#   loso  — 1o across the 5 source-stratified LOSO folds (seed 42)
#
# NOTE 2026-07-25: default changed from seed 2024 to seed 2020. Both stages
# already completed successfully under the OLD default (seeds 7+2024 for
# the initial pass, then redone at 7+2020 via run_5seed_verify_batch.sh on
# 2026-07-24 per user instruction after seed 2024 usage turned out to be
# undisclosed). This script's default is updated for consistency/future
# reruns; it does not retroactively change anything already on disk.
#
# Usage:
#   bash run_promote_1o.sh seeds            # 1o seeds 7 + 2020 (fixed 80:10:10 split)
#   bash run_promote_1o.sh loso             # 1o across 5 LOSO folds (needs SPLITS_DIR)
#   bash run_promote_1o.sh seeds loso       # both, sequentially
#   SEEDS="7 2020" bash run_promote_1o.sh seeds     # override seed list
#
# Env vars (all optional, sensible defaults for the macOS dev mount):
#   FLAT_DIR      16-kHz WAV root                  (default: /Volumes/Evo/MYGARDENBIRD/mygardenbird16khz)
#   SPLITS_CSV    fixed 80:10:10 split CSV, for `seeds` stage
#                 (default: /Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv)
#   SPLITS_DIR    directory containing loso_fold{0..4}.csv, for `loso` stage
#                 (default: /Volumes/Evo/MYGARDENBIRD/metadata16khz/loso_splits)
#   CONDA_ENV     conda environment name            (default: tf215_gpu)

set -euo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv}"
SPLITS_DIR="${SPLITS_DIR:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/loso_splits}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"

if [[ -n "${SEEDS:-}" ]]; then
    # shellcheck disable=SC2206
    SEEDS=($SEEDS)
else
    SEEDS=(7 2020)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_SCRIPT="1o_fcn_epilogue.py"

COMMON_ARGS=(
    --flat_dir "$FLAT_DIR"
    --n_mels 64
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --mixup 0.2
)

run_one() {
    local splits_csv="$1"
    local label="$2"
    local seed="$3"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  1o_mbv3_matchbox  $label  seed=$seed"
    echo "  splits: $splits_csv"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$MODEL_SCRIPT" \
        "${COMMON_ARGS[@]}" \
        --splits_csv "$splits_csv" \
        --random_seed "$seed"

    echo ""
}

stage_seeds() {
    echo ""
    echo "▶▶▶  Stage: seeds — 1o at seeds ${SEEDS[*]} (fixed 80:10:10 split)"
    echo "          extends 1o from 3 to 5 seeds, matching the 1j/1e/1i/1l/1m"
    echo "          five-seed significance table"
    echo ""

    if [[ ! -f "$SPLITS_CSV" ]]; then
        echo "✗ SPLITS_CSV not found: $SPLITS_CSV"
        exit 1
    fi

    for seed in "${SEEDS[@]}"; do
        run_one "$SPLITS_CSV" "5-seed extension" "$seed"
    done
}

stage_loso() {
    echo ""
    echo "▶▶▶  Stage: loso — 1o across 5 source-stratified LOSO folds (seed 42)"
    echo ""

    if [[ ! -d "$SPLITS_DIR" ]]; then
        echo "✗ SPLITS_DIR not found: $SPLITS_DIR"
        echo "  Run build_loso_splits.py first (see PROMOTE_1O_EXPERIMENTS.md Stage 2a)."
        exit 1
    fi

    for fold in 0 1 2 3 4; do
        fold_csv="$SPLITS_DIR/loso_fold${fold}.csv"
        if [[ ! -f "$fold_csv" ]]; then
            echo "✗ Missing fold CSV: $fold_csv"
            exit 1
        fi
        run_one "$fold_csv" "LOSO fold $fold" "42"
    done
}

if [[ $# -eq 0 ]]; then
    echo "Usage: bash run_promote_1o.sh {seeds|loso} [seeds|loso ...]"
    exit 1
fi

PLATFORM=$(python3 -c 'import platform; print(platform.system().lower())')
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  MynaNet — 1o Promotion Runner                                 ║"
echo "║  Platform: $PLATFORM"
echo "║  Timestamp: $TIMESTAMP"
echo "║  Env: $CONDA_ENV"
echo "║  Stages requested: $*"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

for stage in "$@"; do
    case "$stage" in
        seeds) stage_seeds ;;
        loso)  stage_loso ;;
        *)
            echo "Unknown stage: $stage (expected 'seeds' or 'loso')"
            exit 1
            ;;
    esac
done

RESULTS_DIR="results_mygardenbird_1_${PLATFORM}"

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  1o promotion run complete!                                    ║"
echo "║  Results: $RESULTS_DIR/                                        "
echo "║                                                                  ║"
echo "║  Next: Stage 3 (hardware reflash) is manual — see               ║"
echo "║  PROMOTE_1O_EXPERIMENTS.md Stage 3.                             ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
