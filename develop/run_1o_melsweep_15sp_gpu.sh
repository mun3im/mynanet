#!/usr/bin/env bash
# 1o mel-resolution sweep on v2.0 15sp: M=48 and M=80 (M=64 = canonical, already done), 5 seeds, GPU.
# Replaces the paper's twelve-class mel sweep. Dirs differ by mels; guard refuses any overwrite.
set -uo pipefail
cd "$(dirname "$0")"
L=$HOME/mynanet_results/develop/logs_1o_melsweep_15sp
for m in 48 80; do for s in 42 100 786 7 2020; do
  echo "[$(date)] mels=$m seed=$s start" | tee -a $L/queue.log
  conda run -n tf215_gpu python3 1o_fcn_epilogue.py \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --n_mels $m --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 \
    --random_seed $s > $L/1o_mels${m}_rand$s.log 2>&1
  rc=$?; d=$(ls -d results_mygardenbird_1_linux/1o_mbv3_matchbox_15sp_mels${m}_64x184_globalnorm_drop05_rand${s}_warm70_mixup0.2_split80:10:10_linux 2>/dev/null)
  r=$(grep -h "^FP32:" "$d/training_report.txt" 2>/dev/null); echo "[$(date)] mels=$m seed=$s exit=$rc ${r:-FAILED}" | tee -a $L/queue.log
done; done
echo "[$(date)] complete" | tee -a $L/queue.log
