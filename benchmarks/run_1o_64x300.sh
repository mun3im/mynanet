#!/usr/bin/env bash
# Item 6 (added 2026-11-26 mid-sweep): run the flagship 1o variant at the
# same 64x300 front end as the KWS peers (5a-5d), for a direct same-front-end
# comparison row in the KWS peer table -- per user request, since the peers
# were kept at their literature-standard 64x300 rather than switched to
# match 1o's canonical 64x184.
#
# 2026-11-26: reordered per user request to run BEFORE the KWS peers, not
# after -- no longer waits for run_15sp_gap_fill.sh. (That script was killed
# anyway to fix a real stride bug in 5b_dscnn_l_helloedge's architecture;
# see peer_architectures.py and CLAUDE.md for detail. The KWS-peer resume
# now waits for THIS script instead.)
#
# Usage:
#   nohup bash run_1o_64x300.sh > /home/muneim/Dropbox/Conda/mynanet/benchmarks/logs_15sp_gapfill/1o_64x300.log 2>&1 &

set -uo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD_v2_fresh/mygardenbird_metadata/metadata16khz/splits_mip_80_10_10_sitegrouped.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_cpu}"
SEEDS=(42 100 786 7 2020)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs_15sp_gapfill"
mkdir -p "$LOG_DIR"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES=""

echo "[$(date)] === starting 1o@64x300 (5 seeds), runs BEFORE KWS peers per user request ===" | tee -a "$LOG_DIR/gapfill.log"

for seed in "${SEEDS[@]}"; do
    log_file="$LOG_DIR/1o_64x300_rand${seed}.log"
    echo "[$(date)] === 1o@64x300 seed=${seed} ===" | tee -a "$LOG_DIR/gapfill.log"
    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/../develop/1o_fcn_epilogue.py" \
        --flat_dir "$FLAT_DIR" --splits_csv "$SPLITS_CSV" \
        --dropout 0.05 --warmup_epochs 70 --finetune_epochs 20 \
        --mixup 0.2 --force_cpu --front_end 64x300 --random_seed "$seed" \
        > "$log_file" 2>&1
    echo "[$(date)] 1o@64x300 seed=${seed} exit=$?" | tee -a "$LOG_DIR/gapfill.log"
done

echo "[$(date)] === 1o@64x300 sweep complete ===" | tee -a "$LOG_DIR/gapfill.log"
