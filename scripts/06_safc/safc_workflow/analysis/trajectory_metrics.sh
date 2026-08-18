#!/usr/bin/env bash
# PBC repair followed by standard structural analyses for a completed MD case.
set -euo pipefail

CASE_DIR=""
GMX="${GMX:-}"
TPR="md.tpr"
XTC="md.xtc"
OUT_DIR="analysis/trajectory"
INDEX=""
PBC_GROUP="Protein"
FIT_GROUP="Backbone"
OUTPUT_GROUP="Protein"
START_PS=""
END_PS=""
DT_PS=""
HBOND_A="Protein"
HBOND_B="Protein"

usage() {
  cat <<'EOF'
Usage: bash analysis/trajectory_metrics.sh <case_dir> [options]

Options:
  --gmx CMD             GROMACS command (default: $GMX, gmx, or gmx_mpi)
  --tpr FILE            Run input relative to case_dir (default: md.tpr)
  --xtc FILE            Trajectory relative to case_dir (default: md.xtc)
  --out-dir DIR         Output relative to case_dir (default: analysis/trajectory)
  --index FILE          Optional source index relative to case_dir
  --pbc-group NAME      Source group retained for analysis (default: Protein)
  --fit-group NAME      Alignment/RMSD group (default: Backbone)
  --output-group NAME   Group used for Rg/SASA (default: Protein)
  --start-ps PS         First time to analyze
  --end-ps PS           Last time to analyze
  --dt-ps PS            Analysis stride
  --hbond-a NAME        First H-bond group (default: Protein)
  --hbond-b NAME        Second H-bond group (default: Protein)
EOF
}

[[ $# -gt 0 ]] || { usage >&2; exit 2; }
[[ "$1" != -h && "$1" != --help ]] || { usage; exit 0; }
CASE_DIR="$1"; shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gmx) GMX="$2"; shift 2 ;;
    --tpr) TPR="$2"; shift 2 ;;
    --xtc) XTC="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --index) INDEX="$2"; shift 2 ;;
    --pbc-group) PBC_GROUP="$2"; shift 2 ;;
    --fit-group) FIT_GROUP="$2"; shift 2 ;;
    --output-group) OUTPUT_GROUP="$2"; shift 2 ;;
    --start-ps) START_PS="$2"; shift 2 ;;
    --end-ps) END_PS="$2"; shift 2 ;;
    --dt-ps) DT_PS="$2"; shift 2 ;;
    --hbond-a) HBOND_A="$2"; shift 2 ;;
    --hbond-b) HBOND_B="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$GMX" ]]; then
  if command -v gmx >/dev/null 2>&1; then GMX=gmx
  elif command -v gmx_mpi >/dev/null 2>&1; then GMX=gmx_mpi
  else echo "[ERROR] GROMACS not found." >&2; exit 1
  fi
fi

CASE_DIR="$(cd "$CASE_DIR" && pwd)"
for file in "$TPR" "$XTC"; do
  [[ -s "$CASE_DIR/$file" ]] || { echo "[ERROR] Missing $CASE_DIR/$file" >&2; exit 1; }
done

SOURCE_INDEX_ARGS=()
if [[ -n "$INDEX" ]]; then
  if [[ "$INDEX" = /* ]]; then
    INDEX_PATH="$INDEX"
  else
    INDEX_PATH="$CASE_DIR/$INDEX"
  fi
  [[ -s "$INDEX_PATH" ]] || { echo "[ERROR] Missing index $INDEX_PATH" >&2; exit 1; }
  SOURCE_INDEX_ARGS=( -n "$INDEX_PATH" )
fi

OUT_PATH="$CASE_DIR/$OUT_DIR"
mkdir -p "$OUT_PATH"

TIME_ARGS=()
[[ -n "$START_PS" ]] && TIME_ARGS+=( -b "$START_PS" )
[[ -n "$END_PS" ]] && TIME_ARGS+=( -e "$END_PS" )
STRIDE_ARGS=()
[[ -n "$DT_PS" ]] && STRIDE_ARGS+=( -dt "$DT_PS" )

ANALYSIS_NDX="$OUT_PATH/analysis_source.ndx"
ANALYSIS_TPR="$OUT_PATH/analysis.tpr"
WHOLE="$OUT_PATH/whole.xtc"
NOJUMP="$OUT_PATH/nojump.xtc"
CENTERED="$OUT_PATH/centered.xtc"
ALIGNED="$OUT_PATH/aligned.xtc"

echo "[1/11] Build compact analysis index"
"$GMX" select \
  -s "$CASE_DIR/$TPR" \
  "${SOURCE_INDEX_ARGS[@]}" \
  -select "\"Analysis\" group \"$PBC_GROUP\"" \
  -on "$ANALYSIS_NDX"

echo "[2/11] Build compact analysis topology"
printf 'Analysis\n' | "$GMX" convert-tpr \
  -s "$CASE_DIR/$TPR" \
  -n "$ANALYSIS_NDX" \
  -o "$ANALYSIS_TPR"

echo "[3/11] PBC whole on full topology"
printf 'Analysis\n' | "$GMX" trjconv \
  -s "$CASE_DIR/$TPR" \
  -f "$CASE_DIR/$XTC" \
  -n "$ANALYSIS_NDX" \
  -o "$WHOLE" \
  -pbc whole \
  "${TIME_ARGS[@]}"

echo "[4/11] PBC nojump on compact topology"
printf 'System\n' | "$GMX" trjconv \
  -s "$ANALYSIS_TPR" \
  -f "$WHOLE" \
  -o "$NOJUMP" \
  -pbc nojump

echo "[5/11] PBC cluster and center on compact topology"
printf 'System\nSystem\nSystem\n' | "$GMX" trjconv \
  -s "$ANALYSIS_TPR" \
  -f "$NOJUMP" \
  -o "$CENTERED" \
  -pbc cluster \
  -center

echo "[6/11] Fit"
printf '%s\nSystem\n' "$FIT_GROUP" | "$GMX" trjconv \
  -s "$ANALYSIS_TPR" \
  -f "$CENTERED" \
  -o "$ALIGNED" \
  -fit rot+trans \
  "${STRIDE_ARGS[@]}"

echo "[7/11] RMSD"
printf '%s\n%s\n' "$FIT_GROUP" "$FIT_GROUP" | "$GMX" rms -s "$ANALYSIS_TPR" -f "$ALIGNED" -o "$OUT_PATH/rmsd.xvg" -tu ns
echo "[8/11] RMSF"
printf '%s\n' "$FIT_GROUP" | "$GMX" rmsf -s "$ANALYSIS_TPR" -f "$ALIGNED" -o "$OUT_PATH/rmsf.xvg" -res
echo "[9/11] Radius of gyration"
printf '%s\n' "$OUTPUT_GROUP" | "$GMX" gyrate -s "$ANALYSIS_TPR" -f "$ALIGNED" -o "$OUT_PATH/gyrate.xvg"
echo "[10/11] SASA"
printf '%s\n%s\n' "$OUTPUT_GROUP" "$OUTPUT_GROUP" | "$GMX" sasa -s "$ANALYSIS_TPR" -f "$ALIGNED" -o "$OUT_PATH/sasa.xvg"
echo "[11/11] Hydrogen bonds"
printf '%s\n%s\n' "$HBOND_A" "$HBOND_B" | "$GMX" hbond -s "$ANALYSIS_TPR" -f "$ALIGNED" -num "$OUT_PATH/hbond_count.xvg"

awk 'BEGIN{print "time_ns\trmsd_angstrom"} !/^[#@]/{printf "%.6f\t%.6f\n",$1,$2*10}' "$OUT_PATH/rmsd.xvg" > "$OUT_PATH/rmsd_angstrom.tsv"
echo "[done] $OUT_PATH"
