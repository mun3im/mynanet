#!/usr/bin/env bash
# 2026-12-08: friendlyR2 review 1, major comment 5. Adds 5 extra seeds (11/21/31/41/51)
# for 1o, 1l, 1m, 1q so key comparisons have n=10 (min exact p ~0.002).
# Starts after the 1j rerun queue finishes and the GPU has been idle 5 min.
# New seeds give new output dir names, so no existing result is overwritten.
set -uo pipefail
cd "$(dirname "$0")"
L=$HOME/mynanet_results/develop/logs_10seed_ext; mkdir -p $L
until grep -q "1j reruns complete" $HOME/mynanet_results/develop/rerun_1j_20261208/logs/queue.log 2>/dev/null; do sleep 120; done
idle=0
while [ $idle -lt 5 ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then idle=$((idle+1)); else idle=0; fi
  sleep 60
done
F=/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz
C=/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv
COMMON="--flat_dir $F --splits_csv $C --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2"
for s in 11 21 31 41 51; do
  for m in 1o_fcn_epilogue.py 1l_hardswish_ablation.py 1m_se_stochdepth.py 1q_mynanet16x184.py; do
    extra="--n_mels 64"; [ "$m" = 1q_mynanet16x184.py ] && extra=""
    echo "[$(date)] $m seed=$s start" | tee -a $L/queue.log
    conda run -n tf215_gpu python3 $m $COMMON $extra --random_seed $s > $L/${m%.py}_rand$s.log 2>&1
    echo "[$(date)] $m seed=$s exit=$? $(grep -h '^FP32:' $L/${m%.py}_rand$s.log | tail -1)" | tee -a $L/queue.log
  done
done
echo "[$(date)] 10-seed extension complete" | tee -a $L/queue.log
