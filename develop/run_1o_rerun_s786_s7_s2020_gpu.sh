#!/usr/bin/env bash
# 2026-12-07: retrain 1o canonical seeds 786/7/2020 so every canonical 1o seed has the
# full artifact set (model_fp32.keras + weights + tflite + reports); the original
# dirs kept only the INT8 model. With the s42/s100 reruns this forms the canonical set.
set -uo pipefail
cd "$(dirname "$0")"
L=$HOME/mynanet_results/develop/logs_1o_rerun_15sp
for s in 786 7 2020; do
  echo "[$(date)] 1o rerun seed=$s start (GPU)" | tee -a $L/queue.log
  conda run -n tf215_gpu python3 1o_fcn_epilogue.py \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --n_mels 64 --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 \
    --random_seed $s --run_tag rerun20261207 > $L/1o_rerun_rand$s.log 2>&1
  d=$(ls -d results_mygardenbird_1_linux/*rand${s}_warm70_mixup0.2_split80:10:10_linux_rerun20261207 2>/dev/null)
  r=$(grep -h "^FP32:" "$d/training_report.txt" 2>/dev/null); k=$([ -f "$d/model_fp32.keras" ] && echo keras_ok || echo NO_KERAS)
  echo "[$(date)] 1o rerun seed=$s exit=$? ${r:-FAILED} $k" | tee -a $L/queue.log
done
echo "[$(date)] reruns complete" | tee -a $L/queue.log
