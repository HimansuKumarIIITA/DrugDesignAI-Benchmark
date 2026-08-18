#!/usr/bin/env bash
# =============================================================================
# MD trajectory snapshot sampling for ensemble docking
# =============================================================================
# Strategy: discard equilibration (first EQ_FRAC of production), then sample
# N frames uniformly (stride) or randomly from the remaining window.
# Explicit system names are preferred. For this project, use --md-subdir with
# the MD directory name and --tag with the conformational state label.
#
# Usage:
#   bash workflow/sample_snapshots.sh [options]
#
# Options:
#   --mode    quick|full    quick=10 ns / full=100 ns  (default: quick)
#   --replica INT           replica token used in configured paths (default: 1)
#   --case-dir DIR          MD case directory; overrides md/<state>/replicaN
#   --snapshot-dir DIR      trajectory/manifest output directory
#   --receptor-dir DIR      receptor PDB output directory
#   --method  stride|random sampling strategy          (default: stride)
#   --n-frames INT          number of snapshots        (default: mode-dependent)
#   --step-ns FLOAT         one frame every N ns; overrides --n-frames and
#                           uses exact fixed-step sampling within the window
#   --stable-window-ns FLOAT  choose the most stable contiguous window of this
#                             length (ns) using backbone RMSD
#   --rmsd-xvg FILE         existing RMSD XVG to use for stable-window search
#   --last-ns FLOAT         only use the last N ns of trajectory; overrides --eq-frac
#   --eq-frac FLOAT         fraction to discard as EQ  (default: 0.20)
#   --apo                   legacy shortcut for md/apo
#   --md-subdir SUBDIR      MD directory name, e.g. state_a
#   --tag TAG               conformational-state label
#   --xtc FILENAME          use an alternate XTC instead of md.xtc
#   --receptor-selection S  GROMACS selection retained as receptor; default
#                           is 'group "Protein"'. Include cofactors explicitly.
#   --fit-group NAME        receptor-only group used for fitting (default: Backbone)
#   --seed INT              seed for random frame selection (default: 42)
#   --backup-existing       move an existing output run to a timestamped backup
#
# Examples:
#   # Last 40 ns, every 1 ns → 40 frames
#   bash workflow/sample_snapshots.sh --mode full --replica 2 --md-subdir state_a --tag state_a --last-ns 40 --step-ns 1
#   # Final 200 ns, every 1 ns → 200 snapshots
#   bash workflow/sample_snapshots.sh --mode full --replica 1 --md-subdir state_a \
#       --tag state_a --xtc md_protein_cluster_full.xtc --last-ns 200 --step-ns 1
#   # First 20% discarded, 100 frames uniform
#   bash workflow/sample_snapshots.sh --mode full --replica 2 --md-subdir state_a --tag state_a --n-frames 100
#
# Outputs (all under project root):
#   md/snapshots/snap_rep{R}_{tag}/snap_NNN.xtc          aligned slice (internal)
#   docking/receptors_snap_{tag}/snap_NNN.pdb            receptor PDB frames
#   md/snapshots/snap_rep{R}_{tag}/manifest.csv          frame→time mapping
# =============================================================================
set -euo pipefail

# ---- defaults ----------------------------------------------------------------
MODE="quick"
REPLICA=1
METHOD="stride"
N_FRAMES=""          # empty → set by mode or --step-ns
STEP_NS=""           # empty → use --n-frames
STABLE_WINDOW_NS=""  # empty → no RMSD-guided stable-window search
RMSD_XVG=""          # empty → auto-detect or compute if needed
LAST_NS=""           # empty → use --eq-frac
EQ_FRAC=0.20
APO=false
MD_SUBDIR_OVERRIDE=""   # empty → auto from --apo
TAG_OVERRIDE=""         # empty → auto from --apo
XTC_OVERRIDE=""         # empty → use md.xtc
CASE_DIR_OVERRIDE=""
SNAP_DIR_OVERRIDE=""
RECEP_DIR_OVERRIDE=""
RECEPTOR_SELECTION='group "Protein"'
ALIGN_GROUP="Backbone"
RANDOM_SEED=42
BACKUP_EXISTING=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --mode)        MODE="$2";           shift 2 ;;
    --replica)     REPLICA="$2";        shift 2 ;;
    --method)      METHOD="$2";         shift 2 ;;
    --n-frames)    N_FRAMES="$2";       shift 2 ;;
    --step-ns)     STEP_NS="$2";        shift 2 ;;
    --stable-window-ns) STABLE_WINDOW_NS="$2"; shift 2 ;;
    --rmsd-xvg)    RMSD_XVG="$2";       shift 2 ;;
    --last-ns)     LAST_NS="$2";        shift 2 ;;
    --eq-frac)     EQ_FRAC="$2";        shift 2 ;;
    --apo)         APO=true;            shift   ;;
    --md-subdir)   MD_SUBDIR_OVERRIDE="$2"; shift 2 ;;
    --tag)         TAG_OVERRIDE="$2";       shift 2 ;;
    --xtc)         XTC_OVERRIDE="$2";       shift 2 ;;
    --case-dir)    CASE_DIR_OVERRIDE="$2"; shift 2 ;;
    --snapshot-dir) SNAP_DIR_OVERRIDE="$2"; shift 2 ;;
    --receptor-dir) RECEP_DIR_OVERRIDE="$2"; shift 2 ;;
    --receptor-selection) RECEPTOR_SELECTION="$2"; shift 2 ;;
    --fit-group)   ALIGN_GROUP="$2"; shift 2 ;;
    --seed)        RANDOM_SEED="$2"; shift 2 ;;
    --backup-existing) BACKUP_EXISTING=true; shift ;;
    -h|--help) sed -n '2,52p' "$0"; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1"; exit 2 ;;
  esac
done

# ---- validate ----------------------------------------------------------------
is_number() {
  [[ "$1" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]]
}
is_positive_number() {
  is_number "$1" && awk -v value="$1" 'BEGIN {exit !(value > 0)}'
}
if [[ "$MODE" != "quick" && "$MODE" != "full" ]]; then
  echo "[ERROR] --mode must be 'quick' or 'full'"; exit 1
fi
if [[ "$METHOD" != "stride" && "$METHOD" != "random" ]]; then
  echo "[ERROR] --method must be 'stride' or 'random'"; exit 1
fi
[[ "$REPLICA" =~ ^[1-9][0-9]*$ ]] ||
  { echo "[ERROR] --replica must be a positive integer"; exit 1; }
[[ "$RANDOM_SEED" =~ ^-?[0-9]+$ ]] ||
  { echo "[ERROR] --seed must be an integer"; exit 1; }
if [[ -n "$N_FRAMES" && ! "$N_FRAMES" =~ ^[1-9][0-9]*$ ]]; then
  echo "[ERROR] --n-frames must be a positive integer"; exit 1
fi
if [[ -n "$STEP_NS" ]] && ! is_positive_number "$STEP_NS"; then
  echo "[ERROR] --step-ns must be a positive number"; exit 1
fi
if [[ -n "$LAST_NS" ]] && ! is_positive_number "$LAST_NS"; then
  echo "[ERROR] --last-ns must be a positive number"; exit 1
fi
if [[ -n "$STABLE_WINDOW_NS" ]] && ! is_positive_number "$STABLE_WINDOW_NS"; then
  echo "[ERROR] --stable-window-ns must be a positive number"; exit 1
fi
if ! is_number "$EQ_FRAC" ||
   ! awk -v value="$EQ_FRAC" 'BEGIN {exit !(value >= 0 && value < 1)}'; then
  echo "[ERROR] --eq-frac must be at least 0 and less than 1"; exit 1
fi

# ---- mode-dependent defaults -------------------------------------------------
if [[ "$MODE" == "quick" ]]; then
  PROD_NS=10
  : "${N_FRAMES:=20}"    # 20 frames from 10 ns → every 0.5 ns
else
  PROD_NS=100
  : "${N_FRAMES:=100}"   # 100 frames from 100 ns → every 1 ns
fi

if [[ -n "$MD_SUBDIR_OVERRIDE" ]]; then
  MD_SUBDIR="$MD_SUBDIR_OVERRIDE"
elif $APO; then
  MD_SUBDIR="apo"
else
  echo "[ERROR] Provide --md-subdir for explicit state naming (for example state_a)"
  exit 1
fi

if [[ -n "$TAG_OVERRIDE" ]]; then
  TAG="$TAG_OVERRIDE"
elif $APO; then
  TAG="apo"
else
  TAG="$MD_SUBDIR"
fi

# ---- locate GROMACS ----------------------------------------------------------
if   command -v gmx     &>/dev/null; then GMX=gmx
elif command -v gmx_mpi &>/dev/null; then GMX=gmx_mpi
else
  echo "[ERROR] GROMACS not found in PATH"; exit 1
fi
export PATH="$(dirname $GMX):$PATH"
echo "Using GROMACS: $GMX"

# ---- paths -------------------------------------------------------------------
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
resolve_from_root() {
  if [[ "$1" = /* ]]; then printf '%s\n' "$1"; else printf '%s/%s\n' "$ROOT" "$1"; fi
}
if [[ -n "$CASE_DIR_OVERRIDE" ]]; then
  MD_DIR="$(resolve_from_root "$CASE_DIR_OVERRIDE")"
else
  MD_DIR="$ROOT/md/${MD_SUBDIR}/replica${REPLICA}"
fi
if [[ -n "$SNAP_DIR_OVERRIDE" ]]; then
  SNAP_DIR="$(resolve_from_root "$SNAP_DIR_OVERRIDE")"
else
  SNAP_DIR="$ROOT/md/snapshots/snap_rep${REPLICA}_${TAG}"
fi
if [[ -n "$RECEP_DIR_OVERRIDE" ]]; then
  RECEP_DIR="$(resolve_from_root "$RECEP_DIR_OVERRIDE")"
else
  RECEP_DIR="$ROOT/docking/receptors_snap_${TAG}_rep${REPLICA}"
fi
LOG_DIR="$ROOT/logs"

if [[ -e "$SNAP_DIR/manifest.csv" || -e "$RECEP_DIR/snap_001.pdb" ]]; then
  if ! $BACKUP_EXISTING; then
    echo "[ERROR] Snapshot outputs already exist for this state/replica." >&2
    echo "        Use --backup-existing to move them aside before a fresh run." >&2
    exit 1
  fi
  BACKUP_TAG="$(date -u +%Y%m%dT%H%M%SZ)"
  [[ -d "$SNAP_DIR" ]] && mv "$SNAP_DIR" "${SNAP_DIR}.bak-${BACKUP_TAG}"
  [[ -d "$RECEP_DIR" ]] && mv "$RECEP_DIR" "${RECEP_DIR}.bak-${BACKUP_TAG}"
fi
mkdir -p "$SNAP_DIR" "$RECEP_DIR" "$LOG_DIR"

echo "================================================================="
echo " SAFC snapshot sampling"
echo "  mode=${MODE}  replica=${REPLICA}  tag=${TAG}"
echo "  method=${METHOD}  n_frames=${N_FRAMES}  eq_frac=${EQ_FRAC}"
echo "  stable_window_ns=${STABLE_WINDOW_NS:-off}"
echo "  receptor_selection=${RECEPTOR_SELECTION}"
echo "  MD dir : ${MD_DIR}"
echo "  Output : ${RECEP_DIR}"
echo "================================================================="

cd "$MD_DIR"

# Verify required files exist
[[ -f "md.tpr" ]] || { echo "[ERROR] md.tpr not found in $MD_DIR"; exit 1; }
# Determine which XTC to use
if [[ -n "$XTC_OVERRIDE" ]]; then
  [[ -f "$XTC_OVERRIDE" ]] || { echo "[ERROR] --xtc $XTC_OVERRIDE not found in $MD_DIR"; exit 1; }
  INPUT_XTC="$XTC_OVERRIDE"
else
  [[ -f "md.xtc" ]] || { echo "[ERROR] md.xtc not found in $MD_DIR"; exit 1; }
  INPUT_XTC="md.xtc"
fi
echo "  Input trajectory: ${INPUT_XTC}"

# ---- 1. Query trajectory time range (ps) ------------------------------------
echo ""
echo "[1] Querying trajectory time range"
CHECK_LOG="$LOG_DIR/gmx_check_${TAG}_rep${REPLICA}.log"
if ! "$GMX" check -f "$INPUT_XTC" >"$CHECK_LOG" 2>&1; then
  cat "$CHECK_LOG" >&2
  echo "[ERROR] GROMACS could not validate the input trajectory." >&2
  exit 1
fi
FIRST_PS_RAW=$(awk '/Reading frame/ && /time/ {
  for (i=1; i<=NF; i++) if ($i=="time") {print $(i+1); exit}
}' "$CHECK_LOG")
LAST_PS_RAW=$(awk '/Last frame/ && /time/ {
  for (i=1; i<=NF; i++) if ($i=="time") last=$(i+1)
} END {if (last!="") print last}' "$CHECK_LOG")
if [[ ! "$FIRST_PS_RAW" =~ ^-?[0-9]+([.][0-9]+)?$ ||
      ! "$LAST_PS_RAW" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
  cat "$CHECK_LOG" >&2
  echo "[ERROR] Could not parse first/last trajectory times from gmx check." >&2
  exit 1
fi
FIRST_PS=$(python3 -c "print(int(round(float('$FIRST_PS_RAW'))))")
LAST_PS=$(python3 -c "print(int(round(float('$LAST_PS_RAW'))))")
DURATION_PS=$(python3 -c "print($LAST_PS - $FIRST_PS)")
if (( DURATION_PS <= 0 )); then
  echo "[ERROR] Trajectory must contain a positive time span; got ${FIRST_PS}–${LAST_PS} ps." >&2
  exit 1
fi
echo "  Detected trajectory range: ${FIRST_PS}–${LAST_PS} ps"

# Production window: --last-ns takes priority over --eq-frac
if [[ -n "$LAST_NS" ]]; then
  REQUESTED_PS=$(python3 -c "print(int(round(${LAST_NS}*1000)))")
  if (( REQUESTED_PS <= 0 || REQUESTED_PS > DURATION_PS )); then
    echo "[ERROR] --last-ns ${LAST_NS} exceeds the available $(python3 -c "print($DURATION_PS/1000)") ns trajectory span." >&2
    exit 1
  fi
  EQ_PS=$((LAST_PS - REQUESTED_PS))
  WINDOW_METHOD="last_ns"
  echo "  Using last ${LAST_NS} ns  →  start at ${EQ_PS} ps"
else
  EQ_PS=$(python3 -c "print(int(round($FIRST_PS + $DURATION_PS * ${EQ_FRAC})))")
  WINDOW_METHOD="eq_frac"
  echo "  Discarding first ${EQ_PS} ps (${EQ_FRAC} equilibration fraction)"
fi

WINDOW_RMSD_STD="NA"
WINDOW_RMSD_DRIFT="NA"
WINDOW_RMSD_SLOPE="NA"

# --step-ns overrides --n-frames
if [[ -n "$STEP_NS" ]]; then
  N_FRAMES=$(python3 -c "step_ps=int(round(${STEP_NS}*1000)); window_ps=max(0, ${LAST_PS}-${EQ_PS}); print(max(1, window_ps // max(step_ps, 1)))")
  echo "  Step: every ${STEP_NS} ns  →  target ${N_FRAMES} frames"
fi

echo "  Sampling window: ${EQ_PS} – ${LAST_PS} ps  →  ${N_FRAMES} frames"

# ---- 2. Set trajectory groups and references ---------------------------------
echo ""
echo "[2] Setting up trajectory groups"
RECEPTOR_NDX="$SNAP_DIR/receptor_source.ndx"
RECEPTOR_TPR="$SNAP_DIR/receptor.tpr"
echo "  Building receptor-only index and TPR"
"$GMX" select \
  -s md.tpr \
  -select "\"Receptor\" $RECEPTOR_SELECTION" \
  -on "$RECEPTOR_NDX"
printf 'Receptor\n' | "$GMX" convert-tpr \
  -s md.tpr \
  -n "$RECEPTOR_NDX" \
  -o "$RECEPTOR_TPR"
REF_STRUCTURE="$RECEPTOR_TPR"
WHOLE_STRUCTURE="md.tpr"
WHOLE_GROUP="Receptor"
WHOLE_NDX_ARGS=( -n "$RECEPTOR_NDX" )
PBC_GROUP="System"
OUTPUT_GROUP="System"
echo "  Reference: ${REF_STRUCTURE}  |  PBC group: ${PBC_GROUP}  |  Align on: ${ALIGN_GROUP}  |  Output: ${OUTPUT_GROUP}"

# ---- 3. Repair PBC before any RMSD, fitting, or frame extraction -------------
echo ""
echo "[3] Repairing PBC artifacts"

WHOLE_XTC="$SNAP_DIR/pbc_whole.xtc"
NOJUMP_XTC="$SNAP_DIR/pbc_nojump.xtc"
CENTER_XTC="$SNAP_DIR/pbc_center.xtc"

echo "  [3.1] Making selected molecules whole"
echo "${WHOLE_GROUP}" | $GMX trjconv \
  -s "$WHOLE_STRUCTURE" \
  -f "$INPUT_XTC" \
  -o "$WHOLE_XTC" \
  -pbc whole \
  "${WHOLE_NDX_ARGS[@]}" \
  2>&1 | tee "$LOG_DIR/trjconv_whole_${TAG}_rep${REPLICA}.log"

echo "  [3.2] Removing box jumps"
echo "${PBC_GROUP}" | $GMX trjconv \
  -s "$REF_STRUCTURE" \
  -f "$WHOLE_XTC" \
  -o "$NOJUMP_XTC" \
  -pbc nojump \
  2>&1 | tee "$LOG_DIR/trjconv_nojump_${TAG}_rep${REPLICA}.log"

echo "  [3.3] Re-clustering chains and compact centering"
(echo "${PBC_GROUP}"; echo "${PBC_GROUP}"; echo "${PBC_GROUP}") | $GMX trjconv \
  -s "$REF_STRUCTURE" \
  -f "$NOJUMP_XTC" \
  -o "$CENTER_XTC" \
  -pbc cluster \
  -center \
  2>&1 | tee "$LOG_DIR/trjconv_cluster_center_${TAG}_rep${REPLICA}.log"

if [[ -n "$STABLE_WINDOW_NS" ]]; then
  echo ""
  echo "[3b] Locating most stable ${STABLE_WINDOW_NS} ns window from backbone RMSD"

  if [[ -n "$RMSD_XVG" ]]; then
    if [[ "$RMSD_XVG" = /* ]]; then
      RMSD_XVG_PATH="$RMSD_XVG"
    else
      RMSD_XVG_PATH="$MD_DIR/$RMSD_XVG"
    fi
    [[ -f "$RMSD_XVG_PATH" ]] || { echo "[ERROR] --rmsd-xvg $RMSD_XVG not found"; exit 1; }
  else
    RMSD_XVG_PATH=""
    for candidate in \
      "$ROOT/analysis/rmsd_${MD_SUBDIR}_rep${REPLICA}_backbone_current_full.xvg" \
      "$ROOT/analysis/rmsd_${MD_SUBDIR}_rep${REPLICA}_backbone_full.xvg" \
      "$ROOT/analysis/rmsd_${MD_SUBDIR}_rep${REPLICA}_backbone_current.xvg" \
      "$ROOT/analysis/rmsd_${MD_SUBDIR}_rep${REPLICA}_backbone.xvg"
    do
      if [[ -f "$candidate" ]]; then
        RMSD_XVG_PATH="$candidate"
        break
      fi
    done
  fi

  if [[ -z "$RMSD_XVG_PATH" ]]; then
    RMSD_XVG_PATH="$SNAP_DIR/stable_window_rmsd.xvg"
    echo "  RMSD XVG not found; computing backbone RMSD → $RMSD_XVG_PATH"
    printf "%s\n%s\n" "$ALIGN_GROUP" "$ALIGN_GROUP" | $GMX rms \
      -s "$REF_STRUCTURE" \
      -f "$CENTER_XTC" \
      -o "$RMSD_XVG_PATH" \
      -b "$EQ_PS" \
      -tu ns \
      >/dev/null 2>&1
  else
    echo "  Using RMSD profile: $RMSD_XVG_PATH"
  fi

  export RMSD_XVG_PATH EQ_PS LAST_PS STABLE_WINDOW_NS SNAP_DIR
  STABLE_INFO=$(python3 - <<'PYEOF'
import math
import os
import sys
from pathlib import Path

rmsd_path = Path(os.environ["RMSD_XVG_PATH"])
eq_ps = int(os.environ["EQ_PS"])
last_ps = int(os.environ["LAST_PS"])
window_ps = int(round(float(os.environ["STABLE_WINDOW_NS"]) * 1000.0))

times = []
vals = []
with rmsd_path.open() as handle:
    for line in handle:
        if not line.strip() or line[0] in "#@":
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        time_ns = float(parts[0])
        rmsd = float(parts[1])
        time_ps = int(round(time_ns * 1000.0))
        if eq_ps <= time_ps <= last_ps:
            times.append(time_ps)
            vals.append(rmsd)

if len(times) < 2:
    print("[ERROR] Not enough RMSD points for stable-window search", file=sys.stderr)
    sys.exit(1)

best = None
best_key = None
j = 0
for i, start in enumerate(times):
    while j < len(times) and times[j] < start + window_ps:
        j += 1
    if j - i < 2:
        continue
    end = times[j - 1]
    covered = end - start
    if covered < int(0.85 * window_ps):
        continue
    y = vals[i:j]
    x_ns = [(t - start) / 1000.0 for t in times[i:j]]
    mean = sum(y) / len(y)
    std = math.sqrt(sum((v - mean) ** 2 for v in y) / len(y))
    drift = abs(y[-1] - y[0])
    x_mean = sum(x_ns) / len(x_ns)
    denom = sum((x - x_mean) ** 2 for x in x_ns)
    if denom == 0:
        slope = 0.0
    else:
        slope = sum((x - x_mean) * (v - mean) for x, v in zip(x_ns, y)) / denom
    key = (round(std, 8), round(drift, 8), round(abs(slope), 8), start)
    if best is None or key < best_key:
        best = (start, end, std, drift, slope, len(y))
        best_key = key

if best is None:
    print("[ERROR] Failed to identify a stable window", file=sys.stderr)
    sys.exit(1)

print("\t".join([
    str(best[0]),
    str(best[1]),
    f"{best[2]:.6f}",
    f"{best[3]:.6f}",
    f"{best[4]:.6f}",
    str(best[5]),
]))
PYEOF
)

IFS=$'\t' read -r EQ_PS LAST_PS WINDOW_RMSD_STD WINDOW_RMSD_DRIFT WINDOW_RMSD_SLOPE WINDOW_RMSD_POINTS <<< "$STABLE_INFO"
WINDOW_METHOD="stable_rmsd"
echo "  Stable window: ${EQ_PS}–${LAST_PS} ps (${WINDOW_RMSD_POINTS} RMSD points)"
echo "  Stability summary: std=${WINDOW_RMSD_STD} nm  drift=${WINDOW_RMSD_DRIFT} nm  slope=${WINDOW_RMSD_SLOPE} nm/ns"

  if [[ -n "$STEP_NS" ]]; then
    N_FRAMES=$(python3 -c "step_ps=int(round(${STEP_NS}*1000)); window_ps=max(0, ${LAST_PS}-${EQ_PS}); print(max(1, window_ps // max(step_ps, 1)))")
    echo "  Step: every ${STEP_NS} ns  →  target ${N_FRAMES} frames"
  fi

  echo "  Sampling window updated: ${EQ_PS} – ${LAST_PS} ps  →  ${N_FRAMES} frames"
fi

# ---- 4. Align trajectory on protein backbone, trim to production window -----
echo ""
echo "[4] Aligning & trimming trajectory (${EQ_PS}–${LAST_PS} ps)"
(echo "${ALIGN_GROUP}"; echo "${OUTPUT_GROUP}") | $GMX trjconv \
  -s "$REF_STRUCTURE" \
  -f "$CENTER_XTC" \
  -o "$SNAP_DIR/prod_aligned.xtc" \
  -b "$EQ_PS" \
  -e "$LAST_PS" \
  -fit rot+trans \
  2>&1 | tee "$LOG_DIR/trjconv_align_${TAG}_rep${REPLICA}.log"

# ---- 5. Select frame times to extract ---------------------------------------
echo ""
echo "[5] Selecting frame times"
export SNAP_DIR EQ_PS LAST_PS N_FRAMES METHOD STEP_NS WINDOW_METHOD WINDOW_RMSD_STD WINDOW_RMSD_DRIFT WINDOW_RMSD_SLOPE RANDOM_SEED
python3 - <<PYEOF
import os, sys, random
from pathlib import Path

snap_dir  = Path(os.environ["SNAP_DIR"])
eq_ps     = int(os.environ["EQ_PS"])
last_ps   = int(os.environ["LAST_PS"])
n_frames  = int(os.environ["N_FRAMES"])
method    = os.environ["METHOD"]
step_ns_raw = os.environ.get("STEP_NS", "")
window_method = os.environ["WINDOW_METHOD"]
window_rmsd_std = os.environ["WINDOW_RMSD_STD"]
window_rmsd_drift = os.environ["WINDOW_RMSD_DRIFT"]
window_rmsd_slope = os.environ["WINDOW_RMSD_SLOPE"]
random_seed = int(os.environ["RANDOM_SEED"])

window_ps = last_ps - eq_ps
if window_ps <= 0:
    print("[ERROR] Production window is 0 ps after equilibration removal")
    sys.exit(1)

if step_ns_raw:
    step_ps = max(1, int(round(float(step_ns_raw) * 1000.0)))
    times = list(range(eq_ps, last_ps, step_ps))
    if not times:
        times = [eq_ps]
    selection_mode = f"fixed_step_{float(step_ns_raw):g}ns"
elif method == "stride":
    step = window_ps / max(n_frames - 1, 1)
    times = [round(eq_ps + i * step) for i in range(n_frames)]
    selection_mode = "stride"
else:
    all_times = list(range(eq_ps, last_ps + 1))
    k = min(n_frames, len(all_times))
    times = sorted(random.Random(random_seed).sample(all_times, k))
    selection_mode = "random"

times = sorted(dict.fromkeys(times))
n_selected = len(times)

times_path = snap_dir / "selected_times.txt"
with open(times_path, "w") as f:
    for t in times:
        f.write(f"{t}\n")

manifest_path = snap_dir / "manifest.csv"
with open(manifest_path, "w") as f:
    f.write("snap_id,time_ps,window_start_ps,window_end_ps,window_method,selection_mode,rmsd_std_nm,rmsd_drift_nm,rmsd_slope_nm_per_ns\n")
    for i, t in enumerate(times):
        f.write(
            f"snap_{i+1:03d},{t},{eq_ps},{last_ps},{window_method},{selection_mode},{window_rmsd_std},{window_rmsd_drift},{window_rmsd_slope}\n"
        )

print(f"  Selected {n_selected} frames")
print(f"  Time range: {times[0]}–{times[-1]} ps")
print(f"  Selection mode: {selection_mode}")
meta_path = snap_dir / "window_selection.txt"
with open(meta_path, "w") as f:
    f.write(f"window_start_ps={eq_ps}\n")
    f.write(f"window_end_ps={last_ps}\n")
    f.write(f"window_method={window_method}\n")
    f.write(f"selection_mode={selection_mode}\n")
    f.write(f"rmsd_std_nm={window_rmsd_std}\n")
    f.write(f"rmsd_drift_nm={window_rmsd_drift}\n")
    f.write(f"rmsd_slope_nm_per_ns={window_rmsd_slope}\n")
PYEOF

N_FRAMES=$(wc -l < "$SNAP_DIR/selected_times.txt")
echo "  Final frame count: ${N_FRAMES}"

# ---- 6. Extract each selected frame as individual PDB -----------------------
echo ""
echo "[6] Extracting receptor PDB frames"
export OUTPUT_GROUP REF_STRUCTURE
TIMES_FILE="$SNAP_DIR/selected_times.txt"
IDX=1
while IFS= read -r FRAME_PS; do
  SNAP_ID=$(printf "snap_%03d" "$IDX")
  OUT_PDB="$RECEP_DIR/${SNAP_ID}.pdb"

  # gmx trjconv -dump extracts the frame nearest to the given time (ps)
  (echo "${OUTPUT_GROUP}") | $GMX trjconv \
    -s "$REF_STRUCTURE" \
    -f "$SNAP_DIR/prod_aligned.xtc" \
    -o "$OUT_PDB" \
    -dump "$FRAME_PS" \
    2>/dev/null

  echo "  [${IDX}/${N_FRAMES}] ${SNAP_ID}.pdb  (t≈${FRAME_PS} ps)"
  IDX=$((IDX + 1))
done < "$TIMES_FILE"

echo "  Done – ${N_FRAMES} PDB files in $RECEP_DIR"

# ---- Summary ----------------------------------------------------------------
echo ""
echo "================================================================="
echo " Snapshot sampling complete"
echo "  Receptors PDB  : $RECEP_DIR/snap_*.pdb"
echo "  Manifest CSV   : $SNAP_DIR/manifest.csv"
echo "  Next step      : python workflow/select_representative_states.py"
echo "  Then dock with : python workflow/ensemble_docking.py"
echo "================================================================="
