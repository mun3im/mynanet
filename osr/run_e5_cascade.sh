#!/usr/bin/env bash
# E5 -- end-to-end measured cascade (DrongoNet-Micro gate -> MynaNet 1o), 5 seeds.
# CPU ONLY: the GPU is reserved for the MynaNet rigour training.
set -uo pipefail
cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=""
PY=~/miniconda3/envs/tf215_cpu/bin/python
RES=~/Dropbox/Conda/mynanet/results_mygardenbird_1_linux
FLAT=/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz
SPLITS=/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv
GATE=~/Dropbox/Conda/drongonet/deploy/drongonet_micro_int8.tflite
OOD1=/Volumes/Evo/seabad/negative
OOD2=/Volumes/Evo/MYGARDENBIRD/mygardenbirdplus16khz

echo "=== E5 end-to-end cascade, 5 seeds, CPU ($(date)) ==="
for s in 42 100 786 7 2020; do
    D="$RES/1o_mbv3_matchbox_mels64_drop05_rand${s}_warm70_mixup0.2_split80:10:10_linux"
    echo ""
    echo "---- seed $s ($(date)) ----"
    [ -d "$D" ] || { echo "  missing run dir, skipping"; continue; }
    "$PY" e5_cascade_endtoend.py \
        --run_dir "$D" --flat_dir "$FLAT" --splits_csv "$SPLITS" \
        --gate_model "$GATE" --tau 0.35 \
        --ood_nonbird_dir "$OOD1" --ood_species_dir "$OOD2" \
        --limit_nonbird 1200 2>&1 \
      | grep -vE "^20|tensorflow|WARNING|oneDNN|TF-TRT|cpu_feature"
    echo "  [exit ${PIPESTATUS[0]}]"
done
echo ""
echo "=== E5 COMPLETE ($(date)) ==="
"$PY" aggregate_e5.py 2>/dev/null || true
