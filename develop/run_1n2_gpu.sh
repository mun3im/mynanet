#!/bin/bash
# 1n2 (corrected WrenNet log-linear filterbank), 5 seeds, same recipe as 1n.
cd "$(dirname "$0")"
for S in 42 100 786 7 2020; do
  echo "[$(date)] start s$S" >> logs_1n2/queue.log
  conda run -n tf215_gpu python3 1n2_loglinear_filterbank.py --random_seed $S \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --dropout 0.05 --warmup_epochs 70 --mixup 0.2 \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv > logs_1n2/1n2_rand$S.log 2>&1
  R=$(ls -d results_mygardenbird_1_linux/1n2_*rand${S}_warm70_* 2>/dev/null)/results_summary.txt
  echo "[$(date)] done s$S $(tr '\n' ';' < $R 2>/dev/null)" >> logs_1n2/queue.log
done
echo "[$(date)] ALL DONE" >> logs_1n2/queue.log
