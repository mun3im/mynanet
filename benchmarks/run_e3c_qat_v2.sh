#!/bin/bash
# MobileNetV3-Small QAT (fixed pipeline, e3c_qatlib): widths 0.75/1.0 x 5 seeds, paper recipe + 10 QAT epochs.
cd "$(dirname "$0")"
LOG=/home/muneim/mynanet_results/benchmarks/logs_e3c_qat
for W in 0.75 1.0; do for S in 42 100 786 7 2020; do
  echo "[$(date)] start w$W s$S" >> $LOG/queue_v2.log
  conda run -n tf215_gpu python3 e3c_mobilenetv3_qat.py --width $W --lr 3e-3 --seed $S --qat_epochs 10 --tag v2 \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --results_dir /home/muneim/mynanet_results/benchmarks/results_e3c_qat > $LOG/v2_w${W}_s${S}.log 2>&1
  R=/home/muneim/mynanet_results/benchmarks/results_e3c_qat/e3c_mbv3qat_w${W}_lr0.003_seed${S}_v2/training_report.txt
  echo "[$(date)] done w$W s$S exit=$? $(grep -hE '^(FP32|PTQ INT8|QAT fake-quant|INT8) Acc' $R 2>/dev/null | tr -s ' ' | tr '\n' ';')" >> $LOG/queue_v2.log
done; done
echo "[$(date)] ALL DONE" >> $LOG/queue_v2.log
