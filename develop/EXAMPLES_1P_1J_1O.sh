#!/usr/bin/env bash
# Example commands for training and comparing models 1p, 1j, 1o
# This file is for reference — commands are not executed
# Copy/paste as needed into your shell

# ============================================================================
# BASIC: Run all three models with default settings (3 seeds each)
# ============================================================================

# Train all models (1j, 1o, 1p) × 3 seeds each
bash run_variants_1p_1j_1o.sh


# ============================================================================
# SELECTIVE: Run individual models
# ============================================================================

# Train only model 1j (MobileNetV3-SE baseline)
bash run_variants_1p_1j_1o.sh 1j

# Train only model 1o (MatchboxNet compact)
bash run_variants_1p_1j_1o.sh 1o

# Train only model 1p (WrenNet learnable frequency warping)
bash run_variants_1p_1j_1o.sh 1p

# Train 1j and 1o (skip 1p)
bash run_variants_1p_1j_1o.sh 1j 1o


# ============================================================================
# CUSTOM SEEDS: Override default seeds (42, 100, 786)
# ============================================================================

# Train with single seed 42
SEEDS="42" bash run_variants_1p_1j_1o.sh

# Train with two seeds
SEEDS="42 100" bash run_variants_1p_1j_1o.sh

# Train with custom seeds
SEEDS="7 42 2024" bash run_variants_1p_1j_1o.sh 1j


# ============================================================================
# CUSTOM DATA / SPLITS
# ============================================================================

# Use different split ratio (if available)
SPLITS_CSV=/Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_75_10_15.csv \
    bash run_variants_1p_1j_1o.sh

# Use custom dataset directory
FLAT_DIR=/path/to/custom/birds/ \
    SPLITS_CSV=/path/to/custom/split.csv \
    bash run_variants_1p_1j_1o.sh


# ============================================================================
# COMPUTE: CPU vs GPU
# ============================================================================

# Force CPU execution (no CUDA)
CONDA_ENV=tf215_cpu bash run_variants_1p_1j_1o.sh 1j

# Use GPU (default)
CONDA_ENV=tf215_gpu bash run_variants_1p_1j_1o.sh

# Use different conda environment
CONDA_ENV=mynanet_env bash run_variants_1p_1j_1o.sh


# ============================================================================
# COMPARE RESULTS
# ============================================================================

# Parse results from current run directory
python compare_variants_1p_1j_1o.py

# Parse results from specific Linux results directory
python compare_variants_1p_1j_1o.py results_mygardenbird_1_linux/

# Parse results from macOS run
python compare_variants_1p_1j_1o.py results_mygardenbird_1_darwin/

# Output files generated:
# - variants_comparison_summary.csv      (import to spreadsheet)
# - variants_comparison_summary.md       (formatted table)
# - variants_comparison_analysis.txt     (detailed analysis + recommendations)


# ============================================================================
# WORKFLOWS: Common scenarios
# ============================================================================

# --- Scenario 1: Quick comparison (1 seed each, 1j only)
echo "Testing 1j on single seed..."
SEEDS="42" bash run_variants_1p_1j_1o.sh 1j
python compare_variants_1p_1j_1o.py results_mygardenbird_1_linux/

# --- Scenario 2: Full validation (3 seeds all models)
echo "Running full 3-seed comparison..."
bash run_variants_1p_1j_1o.sh
python compare_variants_1p_1j_1o.py results_mygardenbird_1_linux/

# --- Scenario 3: Research mode (1p only, custom frequency warping settings)
echo "Training 1p with custom frequency warping..."
SEEDS="42 100 786" bash run_variants_1p_1j_1o.sh 1p
# (Modify 1p training script for custom --breakpoint_init / --transition_width_init)

# --- Scenario 4: Production baseline (1j only, verify reproducibility)
echo "Reproducing production model 1j..."
SEEDS="42" bash run_variants_1p_1j_1o.sh 1j
# Check: results_mygardenbird_1_linux/1j_mbv3_se_*/model_int8.tflite


# ============================================================================
# INSPECT INDIVIDUAL RUNS
# ============================================================================

# View quick summary for a single run
cat results_mygardenbird_1_linux/1j_mbv3_se_mels64_drop05_rand42_warm70_mixup0.2_split80_10_10_linux/results_summary.txt

# View detailed training report
cat results_mygardenbird_1_linux/1j_mbv3_se_mels64_drop05_rand42_warm70_mixup0.2_split80_10_10_linux/training_report.txt

# View model architecture summary
cat results_mygardenbird_1_linux/1j_mbv3_se_mels64_drop05_rand42_warm70_mixup0.2_split80_10_10_linux/model_summary.txt

# View FP32 classification report (detailed per-class metrics)
cat results_mygardenbird_1_linux/1j_mbv3_se_mels64_drop05_rand42_warm70_mixup0.2_split80_10_10_linux/classification_report_fp32.txt

# View INT8 classification report
cat results_mygardenbird_1_linux/1j_mbv3_se_mels64_drop05_rand42_warm70_mixup0.2_split80_10_10_linux/classification_report_int8.txt

# View confusion matrices
open results_mygardenbird_1_linux/1j_mbv3_se_*/confusion_matrix_fp32.png
open results_mygardenbird_1_linux/1j_mbv3_se_*/confusion_matrix_int8.png

# View training curves
open results_mygardenbird_1_linux/1j_mbv3_se_*/training_history.png


# ============================================================================
# DEPLOYMENT: Convert INT8 model to firmware
# ============================================================================

# Export 1j INT8 model to C array (for Arduino firmware)
bash deploy/convert_xxd.sh \
    results_mygardenbird_1_linux/1j_mbv3_se_mels64_drop05_rand42_warm70_mixup0.2_split80_10_10_linux/model_int8.tflite \
    src/mynanet_model_data \
    g_mynanet_model_data

# Output:
# - src/mynanet_model_data.h (header with extern declaration)
# - src/mynanet_model_data.c (C array with model weights)


# ============================================================================
# BATCH OPERATIONS: Multiple runs
# ============================================================================

# Run all models on multiple dataset splits
for split in splits_mip_80_10_10 splits_mip_75_10_15 splits_mip_70_15_15; do
    echo "Running on split: $split"
    SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD/metadata16khz/${split}.csv" \
        bash run_variants_1p_1j_1o.sh
done

# Run on both CPU and GPU environments
for env in tf215_cpu tf215_gpu; do
    echo "Running on $env"
    CONDA_ENV="$env" bash run_variants_1p_1j_1o.sh 1j
done


# ============================================================================
# TROUBLESHOOTING: Debug commands
# ============================================================================

# Check if conda environments exist
conda env list | grep tf215

# Check if data paths exist
ls /Volumes/Evo/MYGARDENBIRD/mygardenbird16khz/
ls /Volumes/Evo/MYGARDENBIRD/metadata16khz/

# Verify splits CSV format
head -5 /Volumes/Evo/MYGARDENBIRD/metadata16khz/splits_mip_80_10_10.csv

# Check available GPU
nvidia-smi

# Monitor training in real-time (in another terminal)
watch -n 5 nvidia-smi

# Find largest result directories
du -sh results_mygardenbird_1_linux/* | sort -h

# Count completed runs
find results_mygardenbird_1_linux/ -name "results_summary.txt" | wc -l


# ============================================================================
# ARCHIVING: Save results
# ============================================================================

# Tar all results for backup
tar -czf mynanet_1pjo_results_$(date +%Y%m%d).tar.gz results_mygardenbird_1_linux/

# Copy comparison summary to paper directory
cp results_mygardenbird_1_linux/variants_comparison_summary.csv \
   ~/Dropbox/Paper4_Neurocomputing/results_1pjo_comparison.csv

# Generate final report
cat > paper_results_summary.md << 'EOF'
# Model Comparison: 1p (WrenNet), 1j (Baseline), 1o (Compact)

EOF
cat results_mygardenbird_1_linux/variants_comparison_analysis.txt >> paper_results_summary.md
