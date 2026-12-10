#!/usr/bin/env bash
# Resume of run_15sp_gap_fill.sh, 2026-11-26: the original was killed after
# 11.5h on 5b_dscnn_l_helloedge seed=42 with no sign of finishing -- root
# cause was a real bug in peer_architectures.py's build_dscnn_l_helloedge()
# (all 4 blocks used stride=(1,1), ~20x more compute than the Hello Edge
# design intends). Fixed (progressive 2x downsampling in the first two
# blocks); smoke-tested via `python3 peer_architectures.py` -- DS-CNN-L now
# reports 341K params / 333KB INT8, in the expected literature range.
#
# Reordering per user request: 5a already done (unaffected by the bug).
# Remaining order is 5c, 5d, then 5b LAST (so a slow/risky rerun of the
# just-fixed model doesn't block the other two peers again), then YAMNet,
# then the 1o hyperparameter ablation, then the width-multiplier sweep.
#
# Waits for run_1o_64x300.sh to finish first (that one now runs BEFORE the
# KWS peers per user request) rather than running concurrently -- CPU is
# already oversubscribed (load ~16 on 8 cores).
#
# Usage:
#   nohup bash run_15sp_gap_fill_resume.sh > /home/muneim/Dropbox/Conda/mynanet/benchmarks/logs_15sp_gapfill/gapfill_resume_stdout.log 2>&1 &

set -uo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_cpu}"
SEEDS=(42 100 786 7 2020)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_15sp_gapfill"
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=""

COMMON_ARGS=(
    --flat_dir "$FLAT_DIR"
    --splits_csv "$SPLITS_CSV"
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --mixup 0.2
    --force_cpu
)

run_kws_peer() {
    local script="$1" seed="$2"
    local label="${script%.py}"
    local log_file="$LOG_DIR/${label}_rand${seed}.log"
    echo "[$(date)] === KWS peer ${label} seed=${seed} ===" | tee -a "$LOG_DIR/gapfill.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$script" \
        "${COMMON_ARGS[@]}" --random_seed "$seed" \
        > "$log_file" 2>&1
    echo "[$(date)] ${label} seed=${seed} exit=$?" | tee -a "$LOG_DIR/gapfill.log"
}

run_yamnet() {
    local seed="$1"
    local log_file="$LOG_DIR/e4_yamnet_rand${seed}.log"
    echo "[$(date)] === YAMNet transfer seed=${seed} ===" | tee -a "$LOG_DIR/gapfill.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/e4_yamnet_stronger_baseline.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" --seed "$seed" \
        --results_dir "$LOG_DIR/results_e4_yamnet_15sp" \
        > "$log_file" 2>&1
    echo "[$(date)] e4_yamnet seed=${seed} exit=$?" | tee -a "$LOG_DIR/gapfill.log"
}

run_hparam_ablation() {
    local variant="$1" seed="$2"
    shift 2
    local log_file="$LOG_DIR/1o_hparam_${variant}_rand${seed}.log"
    echo "[$(date)] === 1o hparam ablation variant=${variant} seed=${seed} ===" | tee -a "$LOG_DIR/gapfill.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/../develop/1o_fcn_epilogue.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 \
        --force_cpu --random_seed "$seed" "$@" \
        > "$log_file" 2>&1
    echo "[$(date)] 1o hparam ${variant} seed=${seed} exit=$?" | tee -a "$LOG_DIR/gapfill.log"
}

run_width_sweep() {
    local width="$1" seed="$2"
    local log_file="$LOG_DIR/e3_width${width}_rand${seed}.log"
    echo "[$(date)] === width sweep width=${width} seed=${seed} ===" | tee -a "$LOG_DIR/gapfill.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/e3_mobilenetv3_lr_sweep.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --width "$width" --lr 3e-3 --seed "$seed" \
        --results_dir "$LOG_DIR/results_e3_width_15sp" \
        > "$log_file" 2>&1
    echo "[$(date)] width=${width} seed=${seed} exit=$?" | tee -a "$LOG_DIR/gapfill.log"
}

echo "[$(date)] === waiting for run_1o_64x300.sh to finish before resuming KWS peers ===" | tee -a "$LOG_DIR/gapfill.log"
while pgrep -f "run_1o_64x300.sh" > /dev/null 2>&1; do
    sleep 60
done
echo "[$(date)] === run_1o_64x300.sh finished, resuming gap-fill sweep (5c, 5d, 5b-fixed-last, YAMNet, hparam, width) ===" | tee -a "$LOG_DIR/gapfill.log"

# --- Item 1 (reordered): KWS peer retraining, 5a already done ---
for script in 5c_bcresnet8.py 5d_tcresnet14.py 5b_dscnn_l_helloedge.py; do
    for seed in "${SEEDS[@]}"; do
        run_kws_peer "$script" "$seed"
    done
done

# --- Item 2: YAMNet transfer baseline (frozen embeddings, 5 seeds) ---
for seed in "${SEEDS[@]}"; do
    run_yamnet "$seed"
done

# --- Item 3: hyperparameter ablation on 1o (mixup vs SpecAugment vs none) ---
for seed in 42 100; do
    run_hparam_ablation "mixup0.2" "$seed" --mixup 0.2
    run_hparam_ablation "specaugment" "$seed" --specaugment
    run_hparam_ablation "noaug" "$seed"
done

# --- Item 4: MobileNetV3-Small width-multiplier sweep, 64x184 front end ---
for width in 0.5 0.75 1.0; do
    for seed in "${SEEDS[@]}"; do
        run_width_sweep "$width" "$seed"
    done
done

echo "[$(date)] === 15sp gap-fill resume sweep complete ===" | tee -a "$LOG_DIR/gapfill.log"
