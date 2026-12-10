#!/bin/bash
# Rerun every CPU-trained result on GPU (user request 2026-12-09). New dirs only; nothing overwritten.
set -u
D=/home/muneim/Dropbox/Conda/mynanet
FLAT=/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz
CSV=/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv
R=$HOME/mynanet_results/gpu_rerun_20261209; mkdir -p $R/peers $R/logs
Q=$R/logs/queue.log
SEEDS="42 100 786 7 2020"
COMMON="--flat_dir $FLAT --splits_csv $CSV --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2"
run() { local name=$1; shift; echo "[$(date)] $name start" | tee -a $Q
  "$@" > $R/logs/$name.log 2>&1; local rc=$?
  echo "[$(date)] $name exit=$rc $(grep -h 'INT8:\|Accuracy:' $R/logs/$name.log | tail -1 | cut -c1-120)" | tee -a $Q; }
# 1) 1q-16mel (paper's main deployed model), 5 seeds
for s in $SEEDS; do run 1q_rand$s conda run -n tf215_gpu python3 $D/develop/1q_mynanet16x184.py $COMMON --random_seed $s --run_tag gpu20261209; done
echo "[$(date)] 1q done" | tee -a $Q
# 2) 1o @64x300
for s in $SEEDS; do run 1o64x300_rand$s conda run -n tf215_gpu python3 $D/develop/1o_fcn_epilogue.py $COMMON --front_end 64x300 --random_seed $s --run_tag gpu20261209; done
# 3) KWS peers (relative output dir -> run from $R/peers)
cd $R/peers
for p in 5a_matchboxnet_3x2x64 5b_dscnn_l_helloedge 5c_bcresnet8 5d_tcresnet14; do for s in $SEEDS; do
  run ${p}_rand$s conda run -n tf215_gpu python3 $D/benchmarks/$p.py $COMMON --random_seed $s; done; done
# 4) MobileNetV2 widths, 5) MobileNetV3 widths
for w in 0.5 0.75 1.0; do for s in $SEEDS; do run mbv2_w${w}_rand$s conda run -n tf215_gpu python3 $D/benchmarks/e3b_mobilenetv2_width_sweep.py --flat_dir $FLAT --splits_csv $CSV --width $w --lr 3e-3 --seed $s --results_dir $R/mbv2; done; done
for w in 0.75 1.0; do for s in $SEEDS; do run mbv3_w${w}_rand$s conda run -n tf215_gpu python3 $D/benchmarks/e3_mobilenetv3_lr_sweep.py --flat_dir $FLAT --splits_csv $CSV --width $w --lr 3e-3 --seed $s --results_dir $R/mbv3; done; done
# 6) YAMNet heads
cd $D/benchmarks
for h in linear mlp; do for s in $SEEDS; do run yamnet_${h}_rand$s conda run -n tf215_yamnet python3 e4_yamnet_stronger_baseline.py --head_type $h --flat_dir $FLAT --splits_csv $CSV --seed $s --results_dir $R/yamnet; done; done
echo "[$(date)] ALL CPU->GPU reruns complete" | tee -a $Q
