#!/bin/bash
set -e
cd "$(dirname "$0")"
LOG=logs_1o_hparam/rerun_oom_priority.log
echo "[$(date)] === waiting for GPU to free up before rerunning OOM'd specaugment/noaug runs ===" >> "$LOG"
while pgrep -f "Stage9_train_mygardenbird_multifeature.py" > /dev/null; do
  sleep 60
done
echo "[$(date)] === GPU free, rerunning 4 OOM'd runs ===" >> "$LOG"
for variant_args in "specaugment:--specaugment" "noaug:"; do
  variant="${variant_args%%:*}"
  flag="${variant_args#*:}"
  for seed in 42 100; do
    echo "[$(date)] === 1o hparam rerun variant=$variant seed=$seed ===" >> "$LOG"
    conda run -n tf215_gpu python3 1o_fcn_epilogue.py \
      --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
      --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
      --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --random_seed $seed $flag \
      > logs_1o_hparam/1o_hparam_${variant}_gpu_rand${seed}_retry.log 2>&1
    echo "[$(date)] 1o hparam rerun $variant seed=$seed exit=$?" >> "$LOG"
  done
done
echo "[$(date)] === rerun complete ===" >> "$LOG"
