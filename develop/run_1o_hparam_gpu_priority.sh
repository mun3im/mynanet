#!/usr/bin/env bash
# Reprioritized 2026-11-29: 1o hyperparameter ablation (mixup vs SpecAugment
# vs none, on v2.0 15sp site-grouped split) moved ahead of its place in the
# CPU chain (benchmarks/run_15sp_gap_fill_resume.sh, where it's queued
# behind 5c/5d/5b/YAMNet). Waits for the user's own GPU job
# (pipeline/Stage9_train_mygardenbird_multifeature.py, a separate
# MyGardenBird ratio-ablation sweep, not part of this pipeline) to finish on
# its own rather than killing it, then runs on GPU -- CPU is already
# oversubscribed (load ~15.5 on 8 cores from 5c_bcresnet8), so this avoids
# adding more CPU contention.
#
# 3 variants x 2 seeds (42, 100) = 6 runs, using develop/1o_fcn_epilogue.py
# with the same dropout/warmup/finetune/split as the rest of the 15sp chain.
# mixup0.2 variant matches 1o's main locked config exactly (sanity check:
# should reproduce numbers close to RESULTS.md's 1o 64x184 per-seed values
# for 42/100 specifically).
#
# benchmarks/run_15sp_gap_fill_resume.sh's own eventual hparam-ablation
# section is now redundant -- if the CPU chain reaches it after this GPU
# run already produced the 6 results, skip/kill it rather than rerunning.
#
# Usage:
#   nohup bash run_1o_hparam_gpu_priority.sh > /home/muneim/Dropbox/Conda/mynanet/develop/logs_1o_hparam/hparam_gpu_priority.log 2>&1 &

set -uo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
SEEDS=(42 100)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_1o_hparam"
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"

run_hparam_ablation() {
    local variant="$1" seed="$2"
    shift 2
    local log_file="$LOG_DIR/1o_hparam_${variant}_gpu_rand${seed}.log"
    echo "[$(date)] === 1o hparam ablation (GPU) variant=${variant} seed=${seed} ===" | tee -a "$LOG_DIR/hparam_gpu_priority.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/1o_fcn_epilogue.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 \
        --random_seed "$seed" "$@" \
        > "$log_file" 2>&1
    echo "[$(date)] 1o hparam ${variant} (GPU) seed=${seed} exit=$?" | tee -a "$LOG_DIR/hparam_gpu_priority.log"
}

echo "[$(date)] === waiting for Stage9_train_mygardenbird_multifeature.py (user's GPU ratio-ablation job) to finish ===" | tee -a "$LOG_DIR/hparam_gpu_priority.log"
while pgrep -f "Stage9_train_mygardenbird_multifeature.py" > /dev/null 2>&1; do
    sleep 60
done
echo "[$(date)] === GPU free, starting 1o hparam ablation (6 runs) ===" | tee -a "$LOG_DIR/hparam_gpu_priority.log"

for seed in "${SEEDS[@]}"; do
    run_hparam_ablation "mixup0.2" "$seed" --mixup 0.2
    run_hparam_ablation "specaugment" "$seed" --specaugment
    run_hparam_ablation "noaug" "$seed"
done

echo "[$(date)] === 1o hparam ablation GPU priority run complete ===" | tee -a "$LOG_DIR/hparam_gpu_priority.log"
