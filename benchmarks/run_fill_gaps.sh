#!/usr/bin/env bash
# ============================================================================
# run_fill_gaps.sh — complete the canonical n=5 experiment matrix
# ============================================================================
#
# Context (2026-08-02): 1o (MBV3-Matchbox) has been promoted to "the" MynaNet,
# replacing 1j. Seed 2024 is withdrawn; the canonical seed set is
#
#     42, 100, 786, 7, 2020         (n = 5)
#
# Every model in the ablation family (1c–1o) and every Tier-A KWS peer (5a–5d)
# already has all five canonical seeds on disk. What is missing are the
# supporting ablations that were run for 1j but never for 1o, plus the
# EfficientNet-B0 accuracy-ceiling study, which stopped at three seeds.
#
# This script fills exactly those gaps. It adds no new configurations and
# re-runs nothing that already exists.
#
# GAPS FILLED
#   Group A (ceiling)  EfficientNet-B0 at seeds 7, 2020            2 runs
#   Group B (aug)      1o with SpecAugment, 3 seeds                3 runs
#   Group C (mels)     1o at n_mels 48 and 80, 3 seeds each        6 runs
#   Group D (splits)   1o at 70:15:15 and 75:10:15, 3 seeds each   6 runs
#                                                          total  17 runs
#
# Group A is the highest value: it completes the FP32-vs-INT8 quantisation
# collapse result (EfficientNet-B0 drops ~9 pp under PTQ, from ~94.2% FP32 to
# ~85.1% INT8) which is the single strongest unused finding in the project.
# Groups B–D exist only so that the thesis's augmentation, mel-resolution and
# split-robustness claims are backed by the adopted architecture rather than
# inherited from 1j.
#
# USAGE
#   bash run_fill_gaps.sh                  # all groups, in priority order
#   bash run_fill_gaps.sh A                # ceiling only (recommended first)
#   bash run_fill_gaps.sh A B              # selected groups
#   bash run_fill_gaps.sh --dry-run        # print commands, execute nothing
#   bash run_fill_gaps.sh --wait-pid 12345 # queue behind a running GPU job
#
# ENVIRONMENT (override by exporting)
#   FLAT_DIR, SPLITS_CSV, CONDA_ENV
#
# NOTES
#   - Refuses to run without a GPU visible to TensorFlow. A CPU fallback would
#     be slow enough to be useless and risks silently producing results under a
#     different configuration.
#   - The GPU probe captures output to a variable before reading its last line;
#     piping `conda run ... | tail -1` races and intermittently reports a false
#     NO_GPU on a healthy card (observed 2026-07-25).
#   - Existing result directories are never deleted. Runs that already have a
#     result directory are skipped, so the script is safe to re-run after an
#     interruption.
# ============================================================================

set -euo pipefail

FLAT_DIR="${FLAT_DIR:-/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz}"
SPLITS_DIR="${SPLITS_DIR:-/Volumes/Evo/MYGARDENBIRD/metadata16khz}"
SPLITS_CSV="${SPLITS_CSV:-$SPLITS_DIR/splits_mip_80_10_10.csv}"
CONDA_ENV="${CONDA_ENV:-tf215_gpu}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEV_DIR="$REPO_DIR/develop"
RESULTS_1="$REPO_DIR/results_mygardenbird_1_linux"
RESULTS_CEIL="$SCRIPT_DIR/results_effnetb0_ceiling_linux"

CANONICAL_SEEDS=(42 100 786 7 2020)   # seed 2024 withdrawn 2026-08-02
ABLATION_SEEDS=(42 100 786)           # 3 seeds is sufficient for ablations

DRY_RUN=0
WAIT_PID=""
RUN_GROUPS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)  DRY_RUN=1; shift ;;
        --wait-pid) WAIT_PID="$2"; shift 2 ;;
        A|B|C|D|E)  RUN_GROUPS+=("$1"); shift ;;
        *) echo "Unknown argument: $1"; echo "Usage: bash run_fill_gaps.sh [A|B|C|D|E] [--dry-run] [--wait-pid PID]"; exit 1 ;;
    esac
done
[[ ${#RUN_GROUPS[@]} -eq 0 ]] && RUN_GROUPS=(A E B C D)

log() { echo "$(date '+%F %T')  $*"; }

banner() {
    echo ""
    echo "════════════════════════════════════════════════════════════════"
    echo "  $*"
    echo "════════════════════════════════════════════════════════════════"
}

# ---------------------------------------------------------------- preflight
if [[ -n "$WAIT_PID" ]]; then
    log "Waiting for PID $WAIT_PID to exit before starting..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
    log "PID $WAIT_PID has exited."
fi

if [[ $DRY_RUN -eq 0 ]]; then
    log "Checking GPU availability..."
    GPU_RAW=$(conda run -n "$CONDA_ENV" python3 -c "
import tensorflow as tf
print('OK' if tf.config.list_physical_devices('GPU') else 'NO_GPU')" 2>/dev/null || echo "NO_GPU")
    if [[ "$(echo "$GPU_RAW" | tail -1)" != "OK" ]]; then
        echo "✗ No GPU visible to TensorFlow. Refusing to run on CPU."
        echo "  Check 'nvidia-smi' — a driver/library version mismatch usually"
        echo "  needs a reboot. Aborting."
        exit 1
    fi
    log "✓ GPU visible."

    for p in "$FLAT_DIR" "$SPLITS_CSV"; do
        [[ -e "$p" ]] || { echo "✗ Missing required path: $p"; echo "  Is the Evo volume mounted? Override with FLAT_DIR=... SPLITS_CSV=..."; exit 1; }
    done
    log "✓ Dataset paths present."
fi

# ------------------------------------------------------------------ runner
# run_if_missing <result-glob> <description> <command...>
run_if_missing() {
    local glob="$1"; shift
    local desc="$1"; shift
    if compgen -G "$glob" > /dev/null; then
        log "SKIP  $desc  (result directory exists)"
        return 0
    fi
    if [[ $DRY_RUN -eq 1 ]]; then
        echo "DRY-RUN  $desc"
        echo "         $*"
        return 0
    fi
    banner "$desc"
    "$@"
}

TOTAL=0

# ---------------------------------------------------- Group A: EffNet ceiling
run_group_A() {
    banner "GROUP A — EfficientNet-B0 accuracy ceiling, seeds 7 and 2020"
    echo "Completes the FP32-vs-INT8 comparison to n=5. Highest-value gap:"
    echo "EfficientNet-B0 loses ~9 pp under post-training INT8 quantisation,"
    echo "which is the empirical backing for the quantisation-friendly-design"
    echo "argument and reverses the FP32 ranking against MynaNet."
    for seed in 7 2020; do
        run_if_missing \
            "$RESULTS_CEIL/effnetb0_pretrained_mels224_rand${seed}_mixup0.2_split80:10:10_linux" \
            "EfficientNet-B0 ceiling  seed=$seed" \
            conda run -n "$CONDA_ENV" python3 "$SCRIPT_DIR/effnetb0_pretrained_ceiling.py" \
                --flat_dir "$FLAT_DIR" \
                --splits_csv "$SPLITS_CSV" \
                --n_mels 224 \
                --mixup 0.2 \
                --random_seed "$seed"
        TOTAL=$((TOTAL+1))
    done
}

# ------------------------------------------------- Group B: 1o augmentation
run_group_B() {
    banner "GROUP B — 1o with SpecAugment (Mixup-vs-SpecAugment ablation)"
    echo "The augmentation ablation currently in the thesis was measured on the"
    echo "1j backbone. These runs let it be restated on the adopted 1o model."
    for seed in "${ABLATION_SEEDS[@]}"; do
        run_if_missing \
            "$RESULTS_1/1o_mbv3_matchbox_12sp_mels64_drop05_rand${seed}_warm70_specaugment_split80:10:10_linux" \
            "1o SpecAugment  seed=$seed" \
            conda run -n "$CONDA_ENV" python3 "$DEV_DIR/1o_fcn_epilogue.py" \
                --flat_dir "$FLAT_DIR" \
                --splits_csv "$SPLITS_CSV" \
                --n_mels 64 --dropout 0.05 \
                --warmup_epochs 70 --finetune_epochs 20 \
                --specaugment \
                --random_seed "$seed"
        TOTAL=$((TOTAL+1))
    done
}

# ------------------------------------------------- Group C: 1o mel sweep
run_group_C() {
    banner "GROUP C — 1o mel-resolution sweep (n_mels 48, 80)"
    echo "Backs the 'M=64 is optimal across model families' claim with the"
    echo "adopted architecture rather than inheriting it from 1j."
    for nm in 48 80; do
        for seed in "${ABLATION_SEEDS[@]}"; do
            run_if_missing \
                "$RESULTS_1/1o_mbv3_matchbox_12sp_mels${nm}_drop05_rand${seed}_warm70_mixup0.2_split80:10:10_linux" \
                "1o n_mels=$nm  seed=$seed" \
                conda run -n "$CONDA_ENV" python3 "$DEV_DIR/1o_fcn_epilogue.py" \
                    --flat_dir "$FLAT_DIR" \
                    --splits_csv "$SPLITS_CSV" \
                    --n_mels "$nm" --dropout 0.05 \
                    --warmup_epochs 70 --finetune_epochs 20 \
                    --mixup 0.2 \
                    --random_seed "$seed"
            TOTAL=$((TOTAL+1))
        done
    done
}

# ------------------------------------------------- Group D: 1o split robustness
run_group_D() {
    banner "GROUP D — 1o split-ratio robustness (70:15:15, 75:10:15)"
    echo "Demonstrates the result is not an artefact of the 80:10:10 partition."
    for ratio in "70_15_15:70:15:15" "75_10_15:75:10:15"; do
        csv_tag="${ratio%%:*}"; dir_tag="${ratio#*:}"
        csv="$SPLITS_DIR/splits_mip_${csv_tag}.csv"
        if [[ ! -e "$csv" ]]; then
            log "SKIP  split $dir_tag — splits CSV not found at $csv"
            continue
        fi
        for seed in "${ABLATION_SEEDS[@]}"; do
            run_if_missing \
                "$RESULTS_1/1o_mbv3_matchbox_12sp_mels64_drop05_rand${seed}_warm70_mixup0.2_split${dir_tag}_linux" \
                "1o split=$dir_tag  seed=$seed" \
                conda run -n "$CONDA_ENV" python3 "$DEV_DIR/1o_fcn_epilogue.py" \
                    --flat_dir "$FLAT_DIR" \
                    --splits_csv "$csv" \
                    --n_mels 64 --dropout 0.05 \
                    --warmup_epochs 70 --finetune_epochs 20 \
                    --mixup 0.2 \
                    --random_seed "$seed"
            TOTAL=$((TOTAL+1))
        done
    done
}

# --------------------------------------------- Group E: 1h missing seeds
# NOTE: 1h (DS-CNN + SE + residual + attention, widened) is doubly disqualified
# for deployment — it carries multi-head attention, so it needs BATCH_MATMUL,
# absent from the TFLite Micro op set, and at 529.3 kB it also exceeds the
# 512 kB Tier 2 budget. Completing it to n=5 makes the ablation table uniform
# but adds a row that cannot be deployed on either count. Run it for
# completeness, not because it is a candidate.
run_group_E() {
    banner "GROUP E — 1h at seeds 7 and 2020 (completes ablation table to n=5)"
    for seed in 7 2020; do
        run_if_missing \
            "$RESULTS_1/1h_dscnn_se_res_att_wide_mels64_drop05_rand${seed}_warm70_mixup0.2_split80:10:10_linux" \
            "1h  seed=$seed" \
            conda run -n "$CONDA_ENV" python3 "$DEV_DIR/1h_dscnn_se_res_att_wide.py" \
                --flat_dir "$FLAT_DIR" \
                --splits_csv "$SPLITS_CSV" \
                --n_mels 64 --dropout 0.05 \
                --warmup_epochs 70 --finetune_epochs 20 \
                --mixup 0.2 \
                --random_seed "$seed"
        TOTAL=$((TOTAL+1))
    done
}

for g in "${RUN_GROUPS[@]}"; do
    "run_group_$g"
done

echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  Gap-filling complete — $TOTAL run slot(s) processed"
echo "║"
echo "║  Next: re-extract the canonical tables with"
echo "║      python3 $SCRIPT_DIR/extract_canonical.py"
echo "║  and refresh RESULTS_CANONICAL.md in the thesis repo."
echo "║"
echo "║  Reminder: canonical seeds are 42/100/786/7/2020. Seed 2024 is"
echo "║  withdrawn — do not include it in any mean or standard deviation."
echo "╚════════════════════════════════════════════════════════════════╝"
