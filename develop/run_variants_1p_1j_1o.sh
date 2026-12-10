#!/usr/bin/env bash
# Runner for models 1p/1j/1o comparison on 12-class MyGardenBird
#
# Models:
#   1j: MBV3-SE (baseline, best accuracy) — 193,396 params, 267 KB INT8
#   1o: MBV3-Matchbox (compact) — 120,500 params, ~194 KB INT8
#   1p: WrenNet-AdaptiveFreq (learnable frequency warping) — ~150-180K params, ~200 KB INT8
#
# Identical hyperparameters for direct comparison:
#   n_mels=64, dropout=0.05, warmup=70, mixup=0.2, split 80:10:10
#   seeds: 42, 100, 786
#
# Results: results_mygardenbird_1_{darwin|linux}/
#
# Usage:
#   bash run_variants_1p_1j_1o.sh              # all (1j, 1o, 1p) × 3 seeds each
#   bash run_variants_1p_1j_1o.sh 1j           # only 1j (3 seeds)
#   bash run_variants_1p_1j_1o.sh 1o           # only 1o (3 seeds)
#   bash run_variants_1p_1j_1o.sh 1p           # only 1p (3 seeds)
#   bash run_variants_1p_1j_1o.sh 1j 1o        # 1j and 1o only
#   SEEDS="42" bash run_variants_1p_1j_1o.sh   # single seed
#

set -euo pipefail

SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv}"
FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"

if [[ -n "${SEEDS:-}" ]]; then
    # shellcheck disable=SC2206
    SEEDS=($SEEDS)
else
    SEEDS=(42 100 786)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

COMMON_ARGS=(
    --splits_csv "$SPLITS_CSV"
    --flat_dir   "$FLAT_DIR"
    --n_mels 64
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --mixup 0.2
)

CONDA_ENV="${CONDA_ENV:-tf215_gpu}"

run_one() {
    local script="$1"
    local label="$2"
    local seed="$3"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  $label  seed=$seed"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$script" \
        "${COMMON_ARGS[@]}" \
        --random_seed "$seed"

    echo ""
}

run_model() {
    local model_id="$1"

    case "$model_id" in
        1j)
            echo ""
            echo "▶▶▶  1j: MBV3-SE (5×5 dw blocks 3-4, hard-sigmoid SE, best accuracy)"
            echo "          193,396 params | 267 KB INT8 | H7-deployable"
            for seed in "${SEEDS[@]}"; do
                run_one "1j_hardsigmoid_5x5dw.py" "1j_hardsigmoid_5x5dw" "$seed"
            done
            ;;
        1o)
            echo ""
            echo "▶▶▶  1o: MBV3-Matchbox (1j + MatchboxNet FCN epilogue, most compact)"
            echo "          120,500 params | ~194 KB INT8 | H7-deployable"
            for seed in "${SEEDS[@]}"; do
                run_one "1o_fcn_epilogue.py" "1o_fcn_epilogue" "$seed"
            done
            ;;
        1p)
            echo ""
            echo "▶▶▶  1p: WrenNet-AdaptiveFreq (learnable frequency warping, adaptive)"
            echo "          ~150-180K params | ~200 KB INT8 | H7-deployable"
            for seed in "${SEEDS[@]}"; do
                run_one "1p_learnable_freq_warp.py" "1p_learnable_freq_warp" "$seed"
            done
            ;;
        *)
            echo "Unknown model: $model_id"
            exit 1
            ;;
    esac
}

# Determine which models to run
if [[ $# -eq 0 ]]; then
    # Default: all three
    MODELS=(1j 1o 1p)
else
    # User-specified models
    MODELS=("$@")
fi

PLATFORM=$(python3 -c 'import platform; print(platform.system().lower())')
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  MynaNet Series 1 — Models 1p/1j/1o Comparison                ║"
echo "║  Platform: $PLATFORM                                           "
echo "║  Timestamp: $TIMESTAMP                                         "
echo "║  Env: $CONDA_ENV                                               "
echo "║  Seeds: ${SEEDS[@]}                                             "
echo "║  Split: $(basename $SPLITS_CSV .csv)                           "
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

echo "Models to train: ${MODELS[@]}"
echo ""

# Run each model
for model in "${MODELS[@]}"; do
    run_model "$model"
done

RESULTS_DIR="results_mygardenbird_1_${PLATFORM}"

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  All runs complete!                                            ║"
echo "║  Results: $RESULTS_DIR/                                        "
echo "║                                                                ║"
echo "║  Models trained:                                               "
echo "║    • 1j: MBV3-SE (baseline)        → 1j_mbv3_se_*              "
echo "║    • 1o: MBV3-Matchbox (compact)   → 1o_mbv3_matchbox_*        "
echo "║    • 1p: WrenNet (adaptive)        → 1p_wrennet_adaptivefreq_* "
echo "║                                                                ║"
echo "║  For each model/seed, check:                                   "
echo "║    • {model}/results_summary.txt   → quick numbers             "
echo "║    • {model}/training_report.txt   → detailed metrics          "
echo "║    • {model}/confusion_matrix_*.png → per-model visualizations "
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
