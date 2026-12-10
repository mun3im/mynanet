#!/usr/bin/env bash
# 1q-16mel LOSO on v2.0 15sp: same 5 fold CSVs and seed (42) as 1o's 15sp LOSO,
# 1q's own hyperparameters (dropout 0.05, warmup 70, finetune 20, mixup 0.2).
set -uo pipefail
FLAT_DIR="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz"
SPLITS_DIR="/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/loso_splits"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
LOG_DIR="$HOME/mynanet_results/develop/logs_1q_loso_15sp"
mkdir -p "$LOG_DIR"; ln -sfn "$LOG_DIR" "$SCRIPT_DIR/logs_1q_loso_15sp"
for fold in 0 1 2 3 4; do
  echo "[$(date)] 1q LOSO fold=$fold start" | tee -a "$LOG_DIR/queue.log"
  conda run -n tf215_gpu python3 1q_mynanet16x184.py --flat_dir "$FLAT_DIR" \
    --splits_csv "$SPLITS_DIR/loso_fold${fold}.csv" --dropout 0.05 \
    --warmup_epochs 70 --finetune_epochs 20 --mixup 0.2 --random_seed 42 \
    > "$LOG_DIR/1q_loso_fold${fold}.log" 2>&1
  echo "[$(date)] 1q LOSO fold=$fold exit=$?" | tee -a "$LOG_DIR/queue.log"
done
echo "[$(date)] complete" | tee -a "$LOG_DIR/queue.log"
