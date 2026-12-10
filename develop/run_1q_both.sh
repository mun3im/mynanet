#!/usr/bin/env bash
# Runs 1q at both taxonomy sizes, 5 seeds each, sequentially (one GPU).
# 12sp first (faster reference point / sanity check against 1o's own
# 12-species numbers), then 14sp (the actual TailorNet-comparable run).
# Output dirs are named by 1q_mynanet16x184.py itself
# (results_mygardenbird_1q_linux/{12,14}sp_...) -- species count is
# already baked into the dir name via n_classes computed from flat_dir,
# no extra tagging needed here.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEEDS="42 100 786 7 2020"

echo "$(date)  === 1q, 12 species, 5 seeds ==="
FLAT_DIR="/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz" \
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv" \
SPECTROGRAM_DIR="/Volumes/Evo/MYGARDENBIRD/precompute/spectrograms_16k_mels16_hop256_12sp" \
SEEDS="$SEEDS" \
bash "$SCRIPT_DIR/run_1q_16x184.sh"

echo "$(date)  === 1q, 12sp complete. Starting 14 species, 5 seeds ==="
FLAT_DIR="/Volumes/Evo/MYGARDENBIRD/mygardenbird14_16khz" \
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mygardenbird14_80_10_10.csv" \
SPECTROGRAM_DIR="/Volumes/Evo/MYGARDENBIRD/precompute/spectrograms_16k_mels16_hop256_14sp" \
SEEDS="$SEEDS" \
bash "$SCRIPT_DIR/run_1q_16x184.sh"

echo "$(date)  === Both 1q runs complete (12sp + 14sp, 5 seeds each) ==="
