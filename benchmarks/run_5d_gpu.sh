#!/usr/bin/env bash
# GPU-accelerated run of 5d_tcresnet14 (5 seeds), launched 2026-11-29 because
# the GPU was sitting idle while run_15sp_gap_fill_resume.sh's CPU sweep was
# deep into 5c_bcresnet8 seed=100 (~20h in). Runs in PARALLEL with that CPU
# sweep (separate process, own CUDA_VISIBLE_DEVICES) -- does not touch or
# restart the in-progress CPU run. 5d still also appears in the CPU sweep's
# queue; once this GPU run finishes 5d's 5 seeds first, the CPU sweep's own
# 5d attempt will just redo it later on CPU -- harmless duplication, but
# flag before folding results in: prefer whichever finishes with a real,
# complete 5-seed set first, and skip re-running on CPU if this GPU run
# already produced one.
#
# Usage:
#   nohup bash run_5d_gpu.sh > /home/muneim/Dropbox/Conda/mynanet/benchmarks/logs_15sp_gapfill/5d_gpu.log 2>&1 &

set -uo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
SEEDS=(42 100 786 7 2020)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_15sp_gapfill"
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"

echo "[$(date)] === starting 5d_tcresnet14 on GPU (5 seeds), parallel to CPU 5c sweep ===" | tee -a "$LOG_DIR/gapfill_gpu.log"

for seed in "${SEEDS[@]}"; do
    log_file="$LOG_DIR/5d_tcresnet14_gpu_rand${seed}.log"
    echo "[$(date)] === 5d_tcresnet14 (GPU) seed=${seed} ===" | tee -a "$LOG_DIR/gapfill_gpu.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/5d_tcresnet14.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 \
        --mixup 0.2 --random_seed "$seed" \
        > "$log_file" 2>&1
    echo "[$(date)] 5d_tcresnet14 (GPU) seed=${seed} exit=$?" | tee -a "$LOG_DIR/gapfill_gpu.log"
done

echo "[$(date)] === 5d_tcresnet14 GPU sweep complete ===" | tee -a "$LOG_DIR/gapfill_gpu.log"
