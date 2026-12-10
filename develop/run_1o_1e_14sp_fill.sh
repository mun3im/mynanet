#!/usr/bin/env bash
# Fill the two architectures missing from the 14-species / 64x184 Phase-1 batch:
#   1o (MynaNet, the thesis's proposed model) and 1e (best DS-CNN).
# Both are cited throughout the thesis but were absent from the Phase-1 ARCH_ORDER,
# which is why the 14sp set could not be compared like-for-like against the 12sp results.
#
# Waits for the running Phase-1 batch to exit before starting, so the GPU is not shared.
# Params are copied verbatim from the Phase-1 COMMON string.
#
# Queued 2026-08-24.

set -uo pipefail
cd "$(dirname "$0")"

PHASE1_PID="${PHASE1_PID:-3597167}"
FLAT_DIR="/Volumes/Evo/MYGARDENBIRD/mygardenbird14_16khz"
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mygardenbird14_80_10_10.csv"
COMMON="--flat_dir $FLAT_DIR --splits_csv $SPLITS_CSV --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 --n_mels 64"

echo "################################################################"
echo "# 14sp fill: 1o + 1e at 64 mels"
echo "# Waiting for Phase-1 batch (PID $PHASE1_PID) to finish..."
echo "# Started waiting: $(date)"
echo "################################################################"

while kill -0 "$PHASE1_PID" 2>/dev/null; do
    sleep 120
done

echo "Phase-1 batch finished at $(date). Starting fill runs."

# 1o already has seed 42 at 14sp/mels64; 1e has none.
run_one () {
    local script="$1" seed="$2" label="$3"
    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  $label seed=$seed  ($(date))"
    echo "════════════════════════════════════════════════════════════════"
    conda run -n tf215_gpu python3 "$script" $COMMON --random_seed "$seed"
    echo "  [exit code: $?]"
}

for seed in 100 786 7 2020; do
    run_one 1o_fcn_epilogue.py "$seed" "1o (MynaNet)"
done

for seed in 42 100 786 7 2020; do
    run_one 1e_dscnn_se_res.py "$seed" "1e (DS+SE+Res)"
done

echo ""
echo "=== 14sp FILL COMPLETE ($(date)) ==="
echo "1o now has seeds 42,100,786,7,2020; 1e has 42,100,786,7,2020 at 14sp/mels64."
