#!/usr/bin/env bash
# Split-ratio training ablation re-run for 1o on the v2.0 15-species
# dataset, queued to start once the GPU is free.
#
# Mirrors 1j's original ablation exactly (see RESULTS.md: "1j training
# ablation (12-class, single-seed, old headline numbers -- not yet
# re-run for 1o)"): {mixup, specaugment} x {80:10:10, 75:10:15, 70:15:15},
# single seed -- 6 runs total. This is a DIFFERENT axis from the
# mixup/specaugment/noaug-at-fixed-80:10:10 hparam ablation already
# completed on GPU (seeds 42/100) -- that one varied augmentation at a
# fixed split; this one varies the split ratio itself, matching 1j's
# precedent so the +0.56pp mixup-vs-specaugment comparison can be
# re-verified on 1o/15sp. Seed=42 only (not 5 seeds), matching 1j's
# original single-seed design -- this is a methodology-comparison re-run,
# not a seed-variance measurement.

set -euo pipefail

FLAT_DIR="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz"
SPLITS_BASE="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz"
CONDA_ENV="tf215_gpu"
SEED=42

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_SCRIPT="1o_fcn_epilogue.py"
LOG_DIR="$SCRIPT_DIR/logs_1o_splitratio_15sp"
mkdir -p "$LOG_DIR"

COMMON_ARGS=(
    --flat_dir "$FLAT_DIR"
    --n_mels 64
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --random_seed "$SEED"
)

echo "[$(date)] === waiting for GPU to free up (polling every 60s) ===" | tee -a "$LOG_DIR/splitratio_queue.log"
while pgrep -f "run_loso_1o_15sp_gpu_queue.sh" > /dev/null 2>&1; do
    sleep 60
done
echo "[$(date)] === GPU free, starting 1o split-ratio ablation (15sp, seed=$SEED) ===" | tee -a "$LOG_DIR/splitratio_queue.log"

declare -A SPLITS=(
    ["80_10_10"]="$SPLITS_BASE/splits_mip_80_10_10_sitegrouped.csv"
    ["75_10_15"]="$SPLITS_BASE/splits_mip_75_10_15_sitegrouped.csv"
    ["70_15_15"]="$SPLITS_BASE/splits_mip_70_15_15_sitegrouped.csv"
)

for ratio in 80_10_10 75_10_15 70_15_15; do
    split_csv="${SPLITS[$ratio]}"
    if [[ ! -f "$split_csv" ]]; then
        echo "✗ Missing split CSV: $split_csv" | tee -a "$LOG_DIR/splitratio_queue.log"
        exit 1
    fi
    for variant_args in "mixup0.2:--mixup 0.2" "specaugment:--specaugment"; do
        variant="${variant_args%%:*}"
        flag="${variant_args#*:}"
        echo "[$(date)] === 1o splitratio ratio=$ratio variant=$variant seed=$SEED ===" | tee -a "$LOG_DIR/splitratio_queue.log"
        conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/$MODEL_SCRIPT" \
            "${COMMON_ARGS[@]}" \
            --splits_csv "$split_csv" \
            $flag \
            > "$LOG_DIR/1o_splitratio_${ratio}_${variant}.log" 2>&1
        echo "[$(date)] ratio=$ratio variant=$variant exit=$?" | tee -a "$LOG_DIR/splitratio_queue.log"
    done
done

echo "[$(date)] === 1o split-ratio ablation (15sp) complete ===" | tee -a "$LOG_DIR/splitratio_queue.log"
