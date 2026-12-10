#!/usr/bin/env bash
# Appends 1q-16mel to the v2.0 15-species ablation chain, 2026-11-26.
# Rationale: every one of 1a-1o needs external SDRAM for its tensor arena
# (confirmed via the H7 flash sweep); 1q-16mel is the only variant in this
# project that has ever fit the ~523KB internal-SRAM budget (208KB arena at
# 12-class). This reruns it on the v2.0 15-species dataset to see if that
# holds at 15sp too -- a real candidate for replacing 1o as MynaNet, not
# just a footnote. Decision on which (1o vs 1q) is the "real" MynaNet is
# deliberately deferred until both have real 15sp numbers.
#
# Queued sequentially behind benchmarks/run_15sp_gap_fill_resume.sh (CPU is
# already oversubscribed; don't add more contention) -- waits for that
# script to exit, then runs 5 seeds of 1q_mynanet16x184.py here.
#
# Usage:
#   nohup bash run_1q_15sp_sequential.sh > /home/muneim/Dropbox/Conda/mynanet/develop/logs_1q_15sp/1q_15sp.log 2>&1 &

set -uo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_cpu}"
SEEDS=(42 100 786 7 2020)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_1q_15sp"
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=""

echo "[$(date)] === waiting for run_15sp_gap_fill_resume.sh to finish before starting 1q-16mel ===" | tee -a "$LOG_DIR/1q_15sp.log"
while pgrep -f "run_15sp_gap_fill_resume.sh" > /dev/null 2>&1; do
    sleep 60
done
echo "[$(date)] === run_15sp_gap_fill_resume.sh finished, starting 1q-16mel (5 seeds) ===" | tee -a "$LOG_DIR/1q_15sp.log"

for seed in "${SEEDS[@]}"; do
    log_file="$LOG_DIR/1q_16mel_rand${seed}.log"
    echo "[$(date)] === 1q-16mel seed=${seed} ===" | tee -a "$LOG_DIR/1q_15sp.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/1q_mynanet16x184.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 \
        --mixup 0.2 --force_cpu --random_seed "$seed" \
        > "$log_file" 2>&1
    echo "[$(date)] 1q-16mel seed=${seed} exit=$?" | tee -a "$LOG_DIR/1q_15sp.log"
done

echo "[$(date)] === 1q-16mel 15sp sweep complete ===" | tee -a "$LOG_DIR/1q_15sp.log"
