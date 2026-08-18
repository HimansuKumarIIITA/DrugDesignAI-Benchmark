#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 TOOL_NAME PREDICTION_DIR OUTPUT_DIR [THRESHOLD]" >&2
    exit 2
fi

TOOL_NAME="$1"
PRED_DIR="$2"
OUTDIR="$3"
THRESHOLD="${4:-0.5}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
FIGURE_DIR="$REPO_ROOT/scripts/05_admet/figure_generation"
PYTHON="${PYTHON:-python3}"

mkdir -p "$OUTDIR"

echo "============================================================"
echo "ADMET-AI standardized tables + toxicity figure"
echo "Tool:      $TOOL_NAME"
echo "Pred dir:  $PRED_DIR"
echo "Outdir:    $OUTDIR"
echo "Threshold: $THRESHOLD"
echo "Started:   $(date)"
echo "============================================================"

echo
echo "[STEP 1] Generating standardized tables..."
"$PYTHON" "$SCRIPT_DIR/standardize_single_tool_admet_ai_tables.py" \
  --tool-name "$TOOL_NAME" \
  --pred-dir "$PRED_DIR" \
  --outdir "$OUTDIR" \
  --threshold "$THRESHOLD" \
  > "$OUTDIR/standardize_${TOOL_NAME}_admetai_tables.log" 2>&1

tail -20 "$OUTDIR/standardize_${TOOL_NAME}_admetai_tables.log"

echo
echo "[STEP 2] Generating supplementary toxicity figure..."
"$PYTHON" "$FIGURE_DIR/make_single_tool_admet_ai_toxicity_figure.py" \
  --tool-name "$TOOL_NAME" \
  --pred-dir "$PRED_DIR" \
  --outdir "$OUTDIR" \
  --threshold "$THRESHOLD" \
  > "$OUTDIR/make_${TOOL_NAME}_admetai_toxicity_figure.log" 2>&1

tail -20 "$OUTDIR/make_${TOOL_NAME}_admetai_toxicity_figure.log"

echo
echo "[DONE] Finished: $(date)"
echo "Output folder:"
echo "$OUTDIR"

echo
echo "Main standardized tables:"
ls -lh "$OUTDIR"/admetai_*.tsv

echo
echo "Supplementary figure:"
ls -lh "$OUTDIR"/supplementary_figures/Figure_*_ADMETAI_ToxicityOnly_Nature.*
