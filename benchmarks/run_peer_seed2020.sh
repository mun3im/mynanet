#!/usr/bin/env bash
# Replace seed 2024 with seed 2020 for the 4 Tier-A KWS peer benchmarks
# (5a MatchBoxNet, 5b DS-CNN-L, 5c BC-ResNet-8, 5d TC-ResNet-14-1.5).
#
# Background: seed 2024 was used for these peers' "5th seed" in an earlier
# session the user was not aware of / did not sign off on. Per user
# instruction (2026-07-25), every experiment that used seed 2024 is being
# redone at seed 2020 instead, to standardize the whole paper's 5-seed
# convention on 42/100/786/7/2020 (already done for the 1e/1i/1j/1l/1m/1o
# MynaNet family — see run_5seed_verify_batch.sh, completed 2026-07-24).
#
# This script does NOT touch the existing seed 2024 result directories
# (they are left on disk, untouched, for provenance) — it only adds fresh
# seed 2020 runs. Once complete, recompute each peer's 5-seed mean/std
# using seeds 42/100/786/7/2020 (NOT 2024) and update the paper.
#
# Prerequisite: GPU must be working. This script checks first and refuses
# to proceed silently on a broken GPU (see 2026-07-25 NVML/driver version
# mismatch incident — a reboot was needed to fix it).
#
# Usage:
#   bash run_peer_seed2020.sh                # all 4 Tier-A peers, seed 2020 only
#   bash run_peer_seed2020.sh --wait-pid PID  # wait for another GPU job to exit first

set -euo pipefail

WAIT_PID=""
if [[ "${1:-}" == "--wait-pid" ]]; then
    WAIT_PID="$2"
fi

if [[ -n "$WAIT_PID" ]]; then
    echo "$(date)  Waiting for PID $WAIT_PID to exit..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 30
    done
    echo "$(date)  PID $WAIT_PID has exited."
fi

echo "$(date)  Checking GPU availability before starting..."
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
# NOTE: capture to a variable first, then extract the last line — piping
# `conda run ... | tail -1` directly races and intermittently drops the
# output in this environment (observed 2026-07-25: 3/3 false NO_GPU aborts
# on a confirmed-healthy GPU when piped live, 0/5 failures once captured
# in two steps).
GPU_CHECK_RAW=$(conda run -n "$CONDA_ENV" python3 -c "
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print('OK' if gpus else 'NO_GPU')
" 2>/dev/null)
GPU_CHECK=$(echo "$GPU_CHECK_RAW" | tail -1)

if [[ "$GPU_CHECK" != "OK" ]]; then
    echo "✗ No GPU visible to TensorFlow. Refusing to run on CPU (would be extremely"
    echo "  slow and risks silently producing results under a different, unintended"
    echo "  configuration). Check 'nvidia-smi' — if it reports a driver/library"
    echo "  version mismatch, a reboot is likely required. Aborting."
    exit 1
fi
echo "✓ GPU visible. Proceeding."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export SEEDS="2020"
bash run_peer_benchmarks.sh 5a 5b 5c 5d

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  Peer seed-2020 reruns complete!                                ║"
echo "║  Next: recompute each peer's 5-seed mean/std using seeds         ║"
echo "║  42/100/786/7/2020 (NOT 2024), then update mynanet_arxiv.tex     ║"
echo "║  (Table tab:fiveseed peer block, Table tab:comparison, and the   ║"
echo "║  MatchBoxNet head-to-head prose in the peer-comparison section). ║"
echo "╚════════════════════════════════════════════════════════════════╝"
