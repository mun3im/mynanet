#!/usr/bin/env bash
# Regenerate 1o model artifacts for the OSR study.
#
# WHY THIS IS NEEDED: the canonical 1o result directories under
# results_mygardenbird_1_linux/ were pruned of weights after training --
# only seed 7 still has a model_int8.tflite, and none retain
# model_fp32.keras. E1/E2 need BOTH (FP32 for logits + embeddings, INT8 for
# the quantisation comparison), so the seeds must be retrained.
#
# This does NOT change any published number: it reruns the identical
# configuration with the identical seeds, so closed-set accuracy should
# reproduce 94.56 +/- 0.58. If it does not, STOP -- something in the
# pipeline has drifted and the OSR results would be built on sand.
#
# Usage:
#   bash run_osr_retrain.sh                 # all 5 canonical seeds
#   bash run_osr_retrain.sh 42              # a single seed (smoke test)
#   bash run_osr_retrain.sh --wait-pid 1234 # wait for a running GPU job

set -euo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_PY="$SCRIPT_DIR/../develop/1o_fcn_epilogue.py"

# 1o_fcn_epilogue.py has no --output_dir flag -- it always writes its
# results_mygardenbird_1_linux/<run>/ output relative to the process's CWD
# (confirmed by reading the script: os.makedirs(config['output_dir'], ...)
# with no cwd-independent prefix). The canonical location for every existing
# 1o run (including the seed dirs this script is meant to refill) is
# mynanet/results_mygardenbird_1_linux/, NOT mynanet/develop/ and NOT
# mynanet/osr/. Must cd here before invoking the training script, or output
# silently lands wherever this script happened to be launched from -- this
# bit a real run on 2026-08-14 (seed 42 landed in osr/results_mygardenbird_1_linux/
# instead, discovered only by checking the filesystem directly, then moved
# by hand into place). Do not remove this cd.
cd "$SCRIPT_DIR/.."

WAIT_PID=""
if [[ "${1:-}" == "--wait-pid" ]]; then
    WAIT_PID="$2"; shift 2
fi

if [[ $# -gt 0 ]]; then
    SEEDS=("$@")
else
    SEEDS=(42 100 786 7 2020)   # canonical set; 2024 is withdrawn
fi

if [[ -n "$WAIT_PID" ]]; then
    echo "$(date)  waiting for PID $WAIT_PID to exit..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
    while pgrep -f "1o_fcn_epilogue.py" >/dev/null; do sleep 30; done
    echo "$(date)  GPU free."
fi

for d in "$FLAT_DIR" "$(dirname "$SPLITS_CSV")"; do
    [[ -e "$d" ]] || { echo "ERROR: missing path: $d" >&2; exit 1; }
done
[[ -f "$TRAIN_PY" ]] || { echo "ERROR: missing $TRAIN_PY" >&2; exit 1; }

echo "=========================================================="
echo " 1o retrain for OSR study"
echo " seeds:  ${SEEDS[*]}"
echo " flat:   $FLAT_DIR"
echo " splits: $SPLITS_CSV"
echo " expect: INT8 accuracy ~94.56 +/- 0.58 %"
echo "=========================================================="

for seed in "${SEEDS[@]}"; do
    echo ""
    echo "--- seed $seed  ($(date)) ---"
    conda run -n "$CONDA_ENV" --no-capture-output python3 "$TRAIN_PY" \
        --flat_dir "$FLAT_DIR" \
        --splits_csv "$SPLITS_CSV" \
        --random_seed "$seed" \
        --n_mels 64 \
        --dropout 0.05 \
        --warmup_epochs 70 \
        --mixup 0.2
done

echo ""
echo "=========================================================="
echo " done. verify artifacts exist:"
echo "   ls */model_fp32.keras */model_int8.tflite"
echo " then check accuracy reproduces before running the OSR scripts:"
echo "   python3 ~/Dropbox/Conda/mynanet/benchmarks/extract_canonical.py --check"
echo "=========================================================="
