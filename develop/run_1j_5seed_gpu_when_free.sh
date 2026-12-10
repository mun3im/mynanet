#!/usr/bin/env bash
# 2026-12-08 (user request): rerun 1j, all 5 seeds, on GPU once it is free.
# Runs after the 1o s42/s100 GPU reruns finish. 1j has no --run_tag, and its output
# path is relative to CWD, so we run from a separate dir to avoid overwriting the
# canonical 1j results in results_mygardenbird_1_linux/.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
W=$HOME/mynanet_results/develop/rerun_1j_20261208; mkdir -p $W/logs; cd $W
until grep -q "GPU reruns complete" $HOME/mynanet_results/develop/logs_1o_rerun_15sp/queue_gpu_s42_s100.log 2>/dev/null; do sleep 120; done
idle=0
while [ $idle -lt 5 ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then idle=$((idle+1)); else idle=0; fi
  sleep 60
done
for s in 42 100 786 7 2020; do
  echo "[$(date)] 1j seed=$s start (GPU)" | tee -a logs/queue.log
  conda run -n tf215_gpu python3 $D/1j_hardsigmoid_5x5dw.py \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --n_mels 64 --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 \
    --random_seed $s > logs/1j_rand$s.log 2>&1
  r=$(grep -h "^FP32:" results_mygardenbird_1_linux/*rand${s}_*/training_report.txt 2>/dev/null)
  echo "[$(date)] 1j seed=$s exit=$? ${r:-FAILED}" | tee -a logs/queue.log
done
echo "[$(date)] 1j reruns complete" | tee -a logs/queue.log
