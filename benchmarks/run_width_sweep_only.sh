#!/bin/bash
# Skips the (redundant, already covered on GPU) 1o hparam ablation and runs
# only the MobileNetV3-Small width-multiplier sweep (widths 0.5/0.75/1.0,
# 64x184 front end), 5 seeds each.
set -u
# tf215_cpu still ships GPU TensorFlow; without this it grabs the (busy) GPU.
export CUDA_VISIBLE_DEVICES=""
FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_cpu}"
SEEDS=(42 100 786 7 2020)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_15sp_gapfill"
mkdir -p "$LOG_DIR"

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

echo "[$(date)] === width-sweep-only resume: 1o hparam ablation skipped (already complete via GPU path) ===" | tee -a "$LOG_DIR/gapfill.log"
for width in 0.75 1.0; do
    for seed in "${SEEDS[@]}"; do
        run_width_sweep "$width" "$seed"
    done
done
echo "[$(date)] === width sweep complete ===" | tee -a "$LOG_DIR/gapfill.log"
