#!/bin/bash
# MobileNetV2 (ImageNet-pretrained) width sweep, queued after the V3 sweep.
# Same front end (64x184), split, LR 3e-3, seeds as run_width_sweep_only.sh. CPU.
set -u
export CUDA_VISIBLE_DEVICES=""
FLAT_DIR="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz"
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv"
SEEDS=(42 100 786 7 2020)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_15sp_gapfill"
echo "[$(date)] === mbv2: waiting for run_width_sweep_only.sh ===" | tee -a "$LOG_DIR/mbv2.log"
while pgrep -f run_width_sweep_only.sh >/dev/null; do sleep 60; done
for width in 0.5 0.75 1.0; do for seed in "${SEEDS[@]}"; do
  echo "[$(date)] === mbv2 width=$width seed=$seed ===" | tee -a "$LOG_DIR/mbv2.log"
  conda run -n tf215_cpu python3 "$SCRIPT_DIR/e3b_mobilenetv2_width_sweep.py" \
    --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" --width "$width" --lr 3e-3 --seed "$seed" \
    --results_dir "$LOG_DIR/results_e3b_mbv2_width_15sp" > "$LOG_DIR/e3b_mbv2_w${width}_rand${seed}.log" 2>&1
  echo "[$(date)] mbv2 width=$width seed=$seed exit=$?" | tee -a "$LOG_DIR/mbv2.log"
done; done
echo "[$(date)] === mbv2 sweep complete ===" | tee -a "$LOG_DIR/mbv2.log"
