#!/usr/bin/env bash
# LOSO (leave-one-source-out) re-run for 1o on the v2.0 15-species dataset,
# queued to start once the GPU is free (expected ~Sun Dec 6 ~15:00 per user,
# but this polls the actual process rather than trusting the clock).
#
# Mirrors run_promote_1o.sh's `loso` stage exactly: same model script
# (1o_fcn_epilogue.py), same hyperparameters (n_mels=64, dropout=0.05,
# warmup_epochs=70, finetune_epochs=20, mixup=0.2), same single seed (42)
# across the 5 source-stratified folds -- LOSO is a 5-fold CV design, not
# a 5-seed design: 1j's existing LOSO comparator (94.06% +/- 0.98 INT8,
# see RESULTS.md) also used 1 seed x 5 folds, so this keeps the comparison
# apples-to-apples. (The "5 seeds per variant" convention in this project
# applies to the main ablation chain and peer baselines, not to LOSO.)
#
# New fold CSVs built 2026-12-03 for the v2.0 15-class dataset via
# build_loso_splits.py (8655/8655 clips, 1739 sources, sanity-checked:
# every clip appears as test exactly once across the 5 folds, 0 overlaps).
# The old /Volumes/Evo/MYGARDENBIRD/metadata16khz/loso_splits/ folds are
# 12-class and NOT reused here (unlike 1q-16mel's LOSO run, which reused
# 1o's 12-class folds for a now-superseded comparison).

set -euo pipefail

FLAT_DIR="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz"
SPLITS_DIR="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/loso_splits"
CONDA_ENV="tf215_gpu"
SEED=42

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_SCRIPT="1o_fcn_epilogue.py"
LOG_DIR="$SCRIPT_DIR/logs_1o_loso_15sp"
mkdir -p "$LOG_DIR"

COMMON_ARGS=(
    --flat_dir "$FLAT_DIR"
    --n_mels 64
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --mixup 0.2
)

echo "[$(date)] === waiting for GPU to free up (polling every 60s) ===" | tee -a "$LOG_DIR/loso_queue.log"
while false; do
    sleep 60
done
echo "[$(date)] === GPU free, starting 1o LOSO (15sp, 5 folds, seed=$SEED) ===" | tee -a "$LOG_DIR/loso_queue.log"

for fold in 0 1 2 3 4; do
    fold_csv="$SPLITS_DIR/loso_fold${fold}.csv"
    if [[ ! -f "$fold_csv" ]]; then
        echo "✗ Missing fold CSV: $fold_csv" | tee -a "$LOG_DIR/loso_queue.log"
        exit 1
    fi
    echo "[$(date)] === 1o LOSO fold=$fold seed=$SEED ===" | tee -a "$LOG_DIR/loso_queue.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$MODEL_SCRIPT" \
        "${COMMON_ARGS[@]}" \
        --splits_csv "$fold_csv" \
        --random_seed "$SEED" \
        > "$LOG_DIR/1o_loso_fold${fold}.log" 2>&1
    echo "[$(date)] 1o LOSO fold=$fold exit=$?" | tee -a "$LOG_DIR/loso_queue.log"
done

echo "[$(date)] === 1o LOSO (15sp) complete ===" | tee -a "$LOG_DIR/loso_queue.log"
