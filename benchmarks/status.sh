#!/usr/bin/env bash
# Quick status of the gap-filling runs. Safe to call any time.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGDIR="$(cd "$SCRIPT_DIR/../logs" 2>/dev/null && pwd)" || LOGDIR=""

echo "=== running training processes ==="
if pgrep -af "effnetb0_pretrained_ceiling|1h_dscnn|1o_fcn_epilogue" | grep -v pgrep; then :; else
    echo "  (none — all runs finished or not started)"
fi

echo
echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null \
    || echo "  nvidia-smi unavailable"

if [[ -n "$LOGDIR" ]]; then
    LOG=$(ls -t "$LOGDIR"/fill_gaps_*.log 2>/dev/null | head -1)
    if [[ -n "${LOG:-}" ]]; then
        echo
        echo "=== latest log: $LOG ==="
        grep -E "^20[0-9-]+ .*(SKIP|✓|✗)|^  (EfficientNet|1h|1o) |Test Accuracy|INT8 Accuracy|Gap-filling complete" "$LOG" | tail -15
        echo
        echo "  (full log: tail -f $LOG)"
    fi
fi

echo
echo "=== seed completeness ==="
python3 "$SCRIPT_DIR/extract_canonical.py" --check 2>/dev/null | grep -E "INCOMPLETE|All included|complete at n=5" || true
