#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 --prediction-root DIR --output-root DIR [--overwrite]"
    echo
    echo "Runs the single-model ADMET-AI toxicity workflow for ReaSyn, SynFormer and PrexSyn."
}

PRED_ROOT=""
OUTROOT=""
OVERWRITE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prediction-root)
            PRED_ROOT="$2"
            shift 2
            ;;
        --output-root)
            OUTROOT="$2"
            shift 2
            ;;
        --overwrite)
            OVERWRITE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$PRED_ROOT" || -z "$OUTROOT" ]]; then
    echo "ERROR: --prediction-root and --output-root are required." >&2
    usage >&2
    exit 2
fi

if [[ ! -d "$PRED_ROOT" ]]; then
    echo "ERROR: Prediction root does not exist: $PRED_ROOT" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$SCRIPT_DIR/run_single_tool_admet_ai_tables_and_figure.sh"

if [[ ! -f "$RUNNER" ]]; then
    echo "ERROR: Required runner not found: $RUNNER" >&2
    exit 1
fi

mkdir -p "$OUTROOT"

run_one() {
    local tool_name="$1"
    local pred_dir="$PRED_ROOT/$tool_name"
    local outdir="$OUTROOT/$tool_name"

    if [[ ! -d "$pred_dir" ]]; then
        echo "ERROR: Prediction directory not found: $pred_dir" >&2
        return 1
    fi

    if [[ -e "$outdir" && "$OVERWRITE" -ne 1 ]]; then
        echo "ERROR: Output directory already exists: $outdir" >&2
        echo "Use --overwrite to replace model-specific output files." >&2
        return 1
    fi

    if [[ "$OVERWRITE" -eq 1 && -d "$outdir" ]]; then
        find "$outdir" -mindepth 1 -maxdepth 1 -exec rm -r -- {} +
    fi

    mkdir -p "$outdir"

    echo "Running ADMET-AI toxicity workflow for $tool_name"
    echo "Prediction directory: $pred_dir"
    echo "Output directory: $outdir"

    bash "$RUNNER" "$tool_name" "$pred_dir" "$outdir"         2>&1 | tee "$outdir/${tool_name}_single_tool_toxicity_figure.log"
}

run_one "ReaSyn"
run_one "SynFormer"
run_one "PrexSyn"

echo "All requested single-model toxicity workflows finished."
echo "Output root: $OUTROOT"
find "$OUTROOT" -type f \( -name "*.png" -o -name "*.pdf" -o -name "*.tsv" -o -name "*.csv" \) -print
