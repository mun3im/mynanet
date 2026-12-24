#!/bin/bash
# Rerun of the QAT runs whose INT8 bias saturated in v2 (bias-based weight-range floor added).
cd "$(dirname "$0")"
LOG=/home/muneim/mynanet_results/benchmarks/logs_e3c_qat
for WS in "0.75 7" "0.75 786" "1.0 42" "1.0 100" "1.0 786" "1.0 7" "1.0 2020"; do set -- $WS; W=$1; S=$2
  echo "[$(date)] start w$W s$S" >> $LOG/queue_v3.log
  conda run -n tf215_gpu python3 e3c_mobilenetv3_qat.py --width $W --lr 3e-3 --seed $S --qat_epochs 10 --tag v3 \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --results_dir /home/muneim/mynanet_results/benchmarks/results_e3c_qat > $LOG/v3_w${W}_s${S}.log 2>&1
  R=/home/muneim/mynanet_results/benchmarks/results_e3c_qat/e3c_mbv3qat_w${W}_lr0.003_seed${S}_v3/training_report.txt
  echo "[$(date)] done w$W s$S $(grep -hE '^(FP32|PTQ INT8|QAT fake-quant|INT8) Acc|agreement' $R 2>/dev/null | tr -s ' ' | tr '\n' ';')" >> $LOG/queue_v3.log
done
echo "[$(date)] ALL DONE" >> $LOG/queue_v3.log
