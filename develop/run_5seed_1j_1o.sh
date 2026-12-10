#!/usr/bin/env bash
# Fresh 5-seed retrain of 1j and 1o on identical config/codebase snapshot.
#
# Motivation: 1j's on-disk seeds were a mixed vintage (seed42 from 2026-07-17,
# seeds100/786 from 2026-05-08, predating E2/E3 work), and the paper's
# significance-table PER_SEED_INT8 dict was stale relative to even the newer
# seed42 run. This script overwrites all of 1j's and 1o's seed directories
# with fresh runs from one consistent snapshot so every number in the
# 1j-vs-1o comparison is directly comparable.
#
# Waits for an existing GPU job (if any, identified by --wait-pid) to exit
# before starting, so it doesn't contend with LOSO for the GPU.
#
# Usage:
#   bash run_5seed_1j_1o.sh [--wait-pid PID]

set -euo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
SEEDS=(42 100 786 7 2024)

WAIT_PID=""
if [[ "${1:-}" == "--wait-pid" ]]; then
    WAIT_PID="$2"
fi

if [[ -n "$WAIT_PID" ]]; then
    echo "$(date)  Waiting for PID $WAIT_PID (and its process group) to exit..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 30
    done
    echo "$(date)  PID $WAIT_PID has exited. Also waiting for any lingering 1o_fcn_epilogue.py training process..."
    while pgrep -f "1o_fcn_epilogue.py" > /dev/null; do
        sleep 30
    done
    echo "$(date)  GPU is free. Starting 5-seed retrain of 1j and 1o."
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

COMMON_ARGS=(
    --flat_dir "$FLAT_DIR"
    --splits_csv "$SPLITS_CSV"
    --n_mels 64
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --mixup 0.2
)

run_one() {
    local script="$1"
    local label="$2"
    local seed="$3"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  $label  seed=$seed  ($(date))"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$script" \
        "${COMMON_ARGS[@]}" \
        --random_seed "$seed"
}

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  Fresh 5-seed retrain: 1j (hardsigmoid_5x5dw) and 1o (mbv3_matchbox) ║"
echo "║  Seeds: ${SEEDS[*]}"
echo "║  Env:   $CONDA_ENV"
echo "╚════════════════════════════════════════════════════════════════╝"

for seed in "${SEEDS[@]}"; do
    run_one "1j_hardsigmoid_5x5dw.py" "1j_hardsigmoid_5x5dw" "$seed"
done

for seed in "${SEEDS[@]}"; do
    run_one "1o_fcn_epilogue.py" "1o_fcn_epilogue" "$seed"
done

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  5-seed retrain of 1j and 1o complete!                          ║"
echo "╚════════════════════════════════════════════════════════════════╝"
