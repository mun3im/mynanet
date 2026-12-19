#!/bin/bash
# Waits for develop/run_1o_mels16_gpu.sh, then one MobileNetV3-Small w0.75 QAT run (seed 42, GPU).
cd "$(dirname "$0")"
while pgrep -f run_1o_mels16_gpu.sh >/dev/null; do sleep 120; done
echo "[$(date)] e3c w0.75 seed42 start" >> /home/muneim/mynanet_results/benchmarks/logs_e3c_qat/queue.log
conda run -n tf215_gpu python3 e3c_mobilenetv3_qat.py --width 0.75 --lr 3e-3 --seed 42 \
  --flat_dir /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz \
  --splits_csv /Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
  --results_dir /home/muneim/mynanet_results/benchmarks/results_e3c_qat > /home/muneim/mynanet_results/benchmarks/logs_e3c_qat/e3c_w0.75_s42.log 2>&1
echo "[$(date)] e3c exit=$? $(grep -h 'Accuracy' /home/muneim/mynanet_results/benchmarks/results_e3c_qat/*/training_report.txt | tr -s ' ' | tr '\n' ';')" >> /home/muneim/mynanet_results/benchmarks/logs_e3c_qat/queue.log
