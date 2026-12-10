#!/usr/bin/env bash
# Third resume of run_1a_1o_v2_sweep.sh, 2026-11-24 ~21:50.
# Fixes a CWD bug present in resume2_1a_1o_v2_sweep.sh: that script's launch
# command `cd <repo_root> && nohup bash develop/resume2_....sh` left CWD at
# the repo root, so the training scripts' hardcoded-relative output path
# wrote results to a stray ./results_mygardenbird_1_linux/ at the repo root
# instead of develop/results_mygardenbird_1_linux/. This script sets its own
# CWD to develop/ via `cd "$SCRIPT_DIR"` below, so launch it from anywhere.
#
# Also re-queues 1h seed=100: resume2's seed=100 run actually completed
# (confirmed INT8 result existed), but it was accidentally deleted on
# 2026-11-24 ~21:50 when a stale PRE-resume2 stub of the same name under
# develop/ was mistaken for the "real" completed result and the newly
# completed one (sitting at the repo root due to the CWD bug) was deleted
# as a believed duplicate instead. Confirmed complete at time of writing:
# 1a-1g (5 seeds each), 1h seeds 42/786/7/2020. Missing: 1h seed=100.
# 1i seed=42 was in-flight (also written to the wrong place) when this was
# written; let it finish naturally under the old process, move its result
# manually, then launch this script for everything after that.
#
# Usage:
#   nohup bash resume3_1a_1o_v2_sweep.sh > /home/muneim/Dropbox/Conda/mynanet/develop/logs_1a_1o_v2/resume3_sweep.log 2>&1 &

set -euo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_1a_1o_v2"
mkdir -p "$LOG_DIR"

# Critical fix: ensure CWD is develop/ so the training scripts' relative
# output-dir path resolves to develop/results_mygardenbird_1_linux/, not
# the repo root.
cd "$SCRIPT_DIR"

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
    local label="${script%.py}"
    local log_file="$LOG_DIR/${label}_rand${seed}.log"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  $label  seed=$seed  ($(date))"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$script" \
        "${COMMON_ARGS[@]}" \
        --random_seed "$seed" \
        2>&1 | tee "$log_file"
}

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  Ablation chain RESUME #3 (CWD-fixed) on v2.0 dataset           ║"
echo "║  Env:   $CONDA_ENV"
echo "║  CWD:   $SCRIPT_DIR  (fixes resume2's output-path bug)"
echo "║  Flat dir:   $FLAT_DIR"
echo "║  Splits CSV: $SPLITS_CSV"
echo "╚════════════════════════════════════════════════════════════════╝"

# Re-run 1h seed=100 (accidentally deleted, was actually complete)
run_one 1h_dscnn_se_res_att_wide.py 100

# NOTE: 1i's 5 seeds were left to finish under the OLD (CWD-buggy) resume2
# script rather than killed mid-stage, to avoid wasting GPU time already
# spent; each seed's result was moved into develop/results_mygardenbird_1_linux/
# by hand as it completed. By the time this script is launched, 1i should
# already be fully done — do not re-run it here.

# Remaining stages, all 5 seeds each
SEEDS=(42 100 786 7 2020)
REMAINING_STAGES=(
    1j_hardsigmoid_5x5dw.py
    1k_stacked_residual_hswish.py
    1l_hardswish_ablation.py
    1m_se_stochdepth.py
    1n_learnable_freq_warp.py
    1o_fcn_epilogue.py
)

for stage in "${REMAINING_STAGES[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_one "$stage" "$seed"
    done
done

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  1a->1o v2.0 5-seed ablation chain complete (resumed run #3)!   ║"
echo "╚════════════════════════════════════════════════════════════════╝"
