#!/bin/bash
# Item 6 (review major 6): 1o recipe + 1o global normalisation at 16 mel,
# to separate mel count from normalisation in the 1q-vs-1o comparison.
set -uo pipefail
cd "$(dirname "$0")"
L=$HOME/mynanet_results/develop/logs_1o_mels16
for s in 42 100 786 7 2020; do
  echo "[$(date)] mels=16 seed=$s start" | tee -a $L/queue.log
  conda run -n tf215_gpu python3 1o_fcn_epilogue.py \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --n_mels 16 --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 \
    --random_seed $s > $L/1o_mels16_rand$s.log 2>&1
  rc=$?; d=$(ls -d results_mygardenbird_1_linux/1o_mbv3_matchbox_15sp_mels16_64x184_globalnorm_drop05_rand${s}_warm70_mixup0.2_split80:10:10_linux 2>/dev/null)
  r=$(grep -h "^FP32:\|^INT8:" "$d/training_report.txt" 2>/dev/null | tr '\n' ' '); echo "[$(date)] mels=16 seed=$s exit=$rc ${r:-FAILED}" | tee -a $L/queue.log
done
echo "[$(date)] complete" | tee -a $L/queue.log
