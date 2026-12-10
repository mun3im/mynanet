#!/usr/bin/env bash
# 1q (MynaNet, 16x184 front-end) training runner.
#
# 1q is 1o's architecture (MBV3-Matchbox, see 1o_fcn_epilogue.py's own
# docstring) with its mel front-end swapped to match DrongoNet-Micro/
# TailorNet's shared 16x184 tensor exactly, instead of MynaNet's own
# 64-mel/10ms-hop front-end -- see 1q_mynanet16x184.py's module docstring
# for the full rationale (SRAM-vs-SDRAM arena motivation, front-end param
# table, why the target is beating TailorNet's 93.14% 14-species mean).
#
# Target species count is 14 (12 core mygardenbird + Common Myna + Zebra
# Dove), matching TailorNet's own benchmark, NOT mynanet's usual 12-class
# set -- comparing 1q against TailorNet needs the same species list or the
# accuracy numbers aren't comparable. Point FLAT_DIR/SPLITS_CSV at your
# 14-species dataset (see tailornet/data/mygardenbird14/ on the machine
# that has it for the expected species list/layout if you need to build
# an equivalent splits CSV for 1q's own flat_dir).
#
# Usage:
#   bash run_1q_16x184.sh                    # 5 seeds (default), GPU
#   SEEDS="42 100" bash run_1q_16x184.sh      # fewer seeds
#   CONDA_ENV=tf215_cpu bash run_1q_16x184.sh # CPU-only
#   FLAT_DIR=/path SPLITS_CSV=/path bash run_1q_16x184.sh
#   bash run_1q_16x184.sh --wait-pid PID      # wait for another GPU job first

set -euo pipefail

# --- EDIT THESE (or override via env vars) for your Linux/CUDA box ---
# These defaults mirror run_5seed_1j_1o.sh's mygardenbird12 layout, but
# 1q needs the 14-species set -- almost certainly NOT the same paths as
# the 12-species FLAT_DIR/SPLITS_CSV those use. Point at whatever holds
# the 14-species flat_dir/splits_csv on this machine before running.
FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird14_16khz}"
SPLITS_CSV="${SPLITS_CSV:-/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mygardenbird14_80_10_10.csv}"
SPECTROGRAM_DIR="${SPECTROGRAM_DIR:-/Volumes/Evo/MYGARDENBIRD/precompute/spectrograms_16k_mels16_hop256}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"
SEEDS=(${SEEDS:-42 100 786 7 2020})   # 2020 included: TailorNet's best
                                       # seed was 2020 -- matching it lets
                                       # you compare 1q vs TailorNet on the
                                       # same seed, not just the 5-seed mean

WAIT_PID=""
if [[ "${1:-}" == "--wait-pid" ]]; then
    WAIT_PID="$2"
fi

if [[ -n "$WAIT_PID" ]]; then
    echo "$(date)  Waiting for PID $WAIT_PID (and its process group) to exit..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 30
    done
    echo "$(date)  PID $WAIT_PID has exited. Also waiting for any lingering 1q_mynanet16x184.py training process..."
    while pgrep -f "1q_mynanet16x184.py" > /dev/null; do
        sleep 30
    done
    echo "$(date)  GPU is free. Starting 1q training."
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -d "$FLAT_DIR" ]]; then
    echo "ERROR: FLAT_DIR does not exist: $FLAT_DIR" >&2
    echo "  Set FLAT_DIR to your 14-species dataset before running." >&2
    exit 1
fi
if [[ ! -f "$SPLITS_CSV" ]]; then
    echo "ERROR: SPLITS_CSV does not exist: $SPLITS_CSV" >&2
    echo "  Set SPLITS_CSV to your 14-species splits CSV before running." >&2
    exit 1
fi

# --n_mels omitted: 1q's argparse fixes it at 16 (the only valid choice),
# so passing anything else would fail loudly rather than silently retrain
# the wrong shape.
COMMON_ARGS=(
    --flat_dir "$FLAT_DIR"
    --splits_csv "$SPLITS_CSV"
    --spectrogram_dir "$SPECTROGRAM_DIR"
    --dropout 0.05
    --warmup_epochs 70
    --finetune_epochs 20
    --mixup 0.2
)

run_one() {
    local seed="$1"

    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  1q_mynanet16x184  seed=$seed  ($(date))"
    echo "════════════════════════════════════════════════════════════════"
    echo ""

    conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/1q_mynanet16x184.py" \
        "${COMMON_ARGS[@]}" \
        --random_seed "$seed"
}

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  1q (MynaNet, 16x184 front-end) training                        ║"
echo "║  Seeds: ${SEEDS[*]}"
echo "║  Env:   $CONDA_ENV"
echo "║  Flat:  $FLAT_DIR"
echo "║  Splits:$SPLITS_CSV"
echo "║  Target: beat TailorNet's 93.14% 14-species INT8 mean            ║"
echo "╚════════════════════════════════════════════════════════════════╝"

for seed in "${SEEDS[@]}"; do
    run_one "$seed"
done

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  1q training complete!                                           ║"
echo "║  Results: results_mygardenbird_1q_$(uname -s | tr '[:upper:]' '[:lower:]')/"
echo "║  Next: compare per-seed INT8 accuracy against TailorNet's        ║"
echo "║  92.38-93.81%% range / 93.14%% mean (5-seed, 14-species) before   ║"
echo "║  picking a seed to deploy -- see 1q_mynanet16x184.py's docstring ║"
echo "║  for why species count and seed-count must match for a fair      ║"
echo "║  comparison.                                                      ║"
echo "╚════════════════════════════════════════════════════════════════╝"
