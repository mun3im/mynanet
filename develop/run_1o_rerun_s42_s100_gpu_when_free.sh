#!/usr/bin/env bash
# 2026-12-08: replace the CPU-trained 1o seeds 42/100 with GPU runs so the canonical
# 1o set is all-GPU. Waits until no other process is using the GPU (5 consecutive
# idle checks, 1 min apart) so it never competes with the TCN work.
set -uo pipefail
cd "$(dirname "$0")"
L=$HOME/mynanet_results/develop/logs_1o_rerun_15sp
idle=0
while [ $idle -lt 5 ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then idle=$((idle+1)); else idle=0; fi
  sleep 60
done
for s in 42 100; do
  echo "[$(date)] 1o GPU rerun seed=$s start" | tee -a $L/queue_gpu_s42_s100.log
  conda run -n tf215_gpu python3 1o_fcn_epilogue.py \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --n_mels 64 --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 \
    --random_seed $s --run_tag rerun20261208gpu > $L/1o_rerun_gpu_rand$s.log 2>&1
  d=$(ls -d results_mygardenbird_1_linux/*rand${s}_warm70_mixup0.2_split80:10:10_linux_rerun20261208gpu 2>/dev/null)
  r=$(grep -h "^FP32:" "$d/training_report.txt" 2>/dev/null); k=$([ -f "$d/model_fp32.keras" ] && echo keras_ok || echo NO_KERAS)
  echo "[$(date)] 1o GPU rerun seed=$s ${r:-FAILED} $k" | tee -a $L/queue_gpu_s42_s100.log
done
echo "[$(date)] GPU reruns complete" | tee -a $L/queue_gpu_s42_s100.log
