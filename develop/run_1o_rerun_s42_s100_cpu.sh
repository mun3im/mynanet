#!/usr/bin/env bash
# Option C (2026-12-06): rerun 1o canonical seeds 42 and 100 whose result dirs were
# overwritten by later ablations. CPU only (GPU full). Tagged dirs, never overwrite.
set -uo pipefail
cd "$(dirname "$0")"
L=$HOME/mynanet_results/develop/logs_1o_rerun_15sp
for s in 42 100; do
  echo "[$(date)] 1o rerun seed=$s start" | tee -a $L/queue.log
  CUDA_VISIBLE_DEVICES="" conda run -n tf215_cpu python3 1o_fcn_epilogue.py \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --n_mels 64 --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 \
    --random_seed $s --run_tag rerun20261206 > $L/1o_rerun_rand$s.log 2>&1
  echo "[$(date)] 1o rerun seed=$s exit=$?" | tee -a $L/queue.log
done
echo "[$(date)] complete" | tee -a $L/queue.log
