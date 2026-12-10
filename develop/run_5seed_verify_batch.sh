#!/usr/bin/env bash
# Bring 1e/1i/1l/1m up to genuine 5-seed footing, and add a 6th confirmation
# seed (2020) to 1j/1o, replacing 2024 as the standardized 5th seed across
# the whole comparison set.
#
# Background: the paper's significance-table PER_SEED_INT8 dict claims 5-seed
# data (42/100/786/7/2024) for 1e/1i/1l/1m (the latter two tracked there under
# stale internal labels "1p"/"1q"), but no seed7/seed2024 result directory for
# any of these four models exists anywhere on disk (checked both this Linux
# box and for a macOS/_darwin equivalent) — only 1j and 1o (freshly retrained
# 2026-07-24) have verified 5-seed data. This script fills that gap with real
# runs, and standardizes the 5th seed to 2020 (instead of 2024) per user
# request, to get an independent seed-stability check on 1o specifically.
#
# Seeds needed:
#   1e, 1i, 1l, 1m: seeds 7 AND 2020 (only 3 verified seeds exist for these)
#   1j, 1o:         seed 2020 only (already have verified 42/100/786/7/2024;
#                   the existing 2024 runs stay on disk as bonus data, but
#                   2020 becomes the official standardized 5th seed)
#
# Usage:
#   bash run_5seed_verify_batch.sh [--wait-pid PID]

set -euo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"

WAIT_PID=""
if [[ "${1:-}" == "--wait-pid" ]]; then
    WAIT_PID="$2"
fi

if [[ -n "$WAIT_PID" ]]; then
    echo "$(date)  Waiting for PID $WAIT_PID to exit..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 30
    done
    echo "$(date)  PID $WAIT_PID has exited. GPU should be free."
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
    local seed="$2"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  $script  seed=$seed  ($(date))"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$script" \
        "${COMMON_ARGS[@]}" \
        --random_seed "$seed"
}

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  5-seed verification batch: 1e/1i/1l/1m (seeds 7,2020) +        ║"
echo "║  1j/1o (seed 2020 only)                                         ║"
echo "╚════════════════════════════════════════════════════════════════╝"

for script in "1e_dscnn_se_res.py" "1i_inverted_residual.py" "1l_hardswish_ablation.py" "1m_se_stochdepth.py"; do
    for seed in 7 2020; do
        run_one "$script" "$seed"
    done
done

for script in "1j_hardsigmoid_5x5dw.py" "1o_fcn_epilogue.py"; do
    run_one "$script" 2020
done

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  5-seed verification batch complete!                            ║"
echo "╚════════════════════════════════════════════════════════════════╝"
