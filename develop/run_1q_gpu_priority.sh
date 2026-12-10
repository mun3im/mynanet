#!/usr/bin/env bash
# Reprioritized 2026-11-29 per user request ("do 1q first"): instead of
# waiting behind the width-multiplier sweep in the original CPU chain
# (develop/run_1q_15sp_sequential.sh, which waits for the whole
# run_15sp_gap_fill_resume.sh to finish), this waits only for the GPU
# 5d_tcresnet14 sweep (benchmarks/run_5d_gpu.sh) to finish, then runs
# 1q-16mel's 5 seeds on GPU immediately after -- moving 1q ahead of the
# hparam ablation and width sweep in practice.
#
# develop/run_1q_15sp_sequential.sh is left as-is (not killed) in case the
# CPU chain reaches it before this GPU run does; if both produce a full
# 5-seed set, prefer the one that completes first and treat the other as
# redundant.
#
# Usage:
#   nohup bash run_1q_gpu_priority.sh > /home/muneim/Dropbox/Conda/mynanet/develop/logs_1q_15sp/1q_gpu_priority.log 2>&1 &

set -uo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
SEEDS=(42 100 786 7 2020)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_1q_15sp"
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"

echo "[$(date)] === waiting for run_5d_gpu.sh to finish before starting 1q-16mel on GPU ===" | tee -a "$LOG_DIR/1q_gpu_priority.log"
while pgrep -f "run_5d_gpu.sh" > /dev/null 2>&1; do
    sleep 60
done
echo "[$(date)] === run_5d_gpu.sh finished, starting 1q-16mel on GPU (5 seeds) ===" | tee -a "$LOG_DIR/1q_gpu_priority.log"

for seed in "${SEEDS[@]}"; do
    log_file="$LOG_DIR/1q_16mel_gpu_rand${seed}.log"
    echo "[$(date)] === 1q-16mel (GPU) seed=${seed} ===" | tee -a "$LOG_DIR/1q_gpu_priority.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/1q_mynanet16x184.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 \
        --mixup 0.2 --random_seed "$seed" \
        > "$log_file" 2>&1
    echo "[$(date)] 1q-16mel (GPU) seed=${seed} exit=$?" | tee -a "$LOG_DIR/1q_gpu_priority.log"
done

echo "[$(date)] === 1q-16mel GPU priority sweep complete ===" | tee -a "$LOG_DIR/1q_gpu_priority.log"
