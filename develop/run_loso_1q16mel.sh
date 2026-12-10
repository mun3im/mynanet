#!/usr/bin/env bash
# LOSO (leave-one-source-out) training for MynaNet 1q (16-mel front end),
# mirroring run_promote_1o.sh's `loso` stage exactly: same 5 source-
# stratified fold CSVs (dataset-source splits are architecture-independent,
# so 1o's existing loso_fold{0..4}.csv are reused as-is, not regenerated),
# same seed (42, matching 1o's own LOSO run for a fair comparison), same
# warmup/finetune/dropout/mixup hyperparameters -- only the training
# script (1q_mynanet16x184.py) and --n_mels (16, not 64) differ.
#
# Launched 2026-08-27 per user request: 1q-16mel is now the flagship
# deployment variant and needs the same source-disjoint robustness check
# as 1o (Table 13 / tab:loso in mynanet_acm_tecs.tex).
#
# Usage: bash run_loso_1q16mel.sh
set -euo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_DIR="${SPLITS_DIR:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/loso_splits}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
SEED="${SEED:-42}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_SCRIPT="1q_mynanet16x184.py"

COMMON_ARGS=(
    --flat_dir "$FLAT_DIR"
    --n_mels 16
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --mixup 0.2
)

if [[ ! -d "$SPLITS_DIR" ]]; then
    echo "✗ SPLITS_DIR not found: $SPLITS_DIR"
    exit 1
fi

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  MynaNet 1q (16-mel) — LOSO Runner                              ║"
echo "║  seed=$SEED, 5 folds, splits_dir=$SPLITS_DIR"
echo "╚════════════════════════════════════════════════════════════════╝"

for fold in 0 1 2 3 4; do
    fold_csv="$SPLITS_DIR/loso_fold${fold}.csv"
    if [[ ! -f "$fold_csv" ]]; then
        echo "✗ Missing fold CSV: $fold_csv"
        exit 1
    fi

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  1q_mynanet16x184  LOSO fold $fold  seed=$SEED"
    echo "  splits: $fold_csv"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$MODEL_SCRIPT" \
        "${COMMON_ARGS[@]}" \
        --splits_csv "$fold_csv" \
        --random_seed "$SEED"

    echo ""
done

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  1q-16mel LOSO run complete (5/5 folds)                         ║"
echo "╚════════════════════════════════════════════════════════════════╝"
