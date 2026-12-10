#!/usr/bin/env bash
# YAMNet frozen-embedding baselines, v2.0 15sp, raw-waveform input, 5 seeds x {linear, mlp}.
# GPU (free as of 2026-12-07). Embeddings cached once; later runs skip audio loading.
set -uo pipefail
cd "$(dirname "$0")"
L=$HOME/mynanet_results/benchmarks/logs_yamnet_15sp
for head in linear mlp; do for s in 42 100 786 7 2020; do
  echo "[$(date)] $head seed=$s start" | tee -a $L/queue.log
  conda run -n tf215_yamnet python3 e4_yamnet_stronger_baseline.py --head_type $head \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --seed $s --results_dir $L/results_e4_yamnet_15sp > $L/yamnet_${head}_rand$s.log 2>&1
  rc=$?; grep -q "Accuracy:" $L/results_e4_yamnet_15sp/e4_yamnet_${head}_seed$s/training_report.txt 2>/dev/null && st=OK || st=FAILED
  echo "[$(date)] $head seed=$s exit=$rc $st" | tee -a $L/queue.log
done; done
echo "[$(date)] complete" | tee -a $L/queue.log
