#!/usr/bin/env bash
# Run GROMACS from a user-prepared complex.gro/topol.top system.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE=""
REPLICA=1
PROD_NS=100
NTOMP=8
GPU_ID=""
MAXWARN=0
CASE_DIR_OVERRIDE=""
SOLVENT_GRO="spc216.gro"
SOLVENT_GROUP="SOL"
POSITIVE_ION="NA"
NEGATIVE_ION="CL"
SALT_MOLAR="0.15"
BOX_DISTANCE="1.2"
BOX_TYPE="dodecahedron"

usage() {
  cat <<'EOF'
Usage: bash workflow/run_md.sh --state NAME [options]

The directory md/NAME/replicaN must already contain complex.gro, topol.top,
and all topology includes. Molecular preparation is not performed here.

Options:
  --replica N       Replica number (default: 1)
  --case-dir DIR    Prepared case directory; overrides md/NAME/replicaN
  --prod-ns N       Production length in ns (default: 100)
  --ntomp N         OpenMP threads (default: 8)
  --gpu-id ID       Enable GPU offload on this device; omit for CPU
  --maxwarn N       grompp maximum warnings (default: 0)
  --solvent-gro F   GROMACS solvent coordinates (default: spc216.gro)
  --solvent-group G Solvent group selected by genion (default: SOL)
  --positive-ion N  Positive ion name (default: NA)
  --negative-ion N  Negative ion name (default: CL)
  --salt-molar M    Salt concentration in mol/L (default: 0.15)
  --box-distance NM Solute-to-box distance in nm (default: 1.2)
  --box-type NAME   GROMACS box type (default: dodecahedron)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --state) STATE="$2"; shift 2 ;;
    --replica) REPLICA="$2"; shift 2 ;;
    --case-dir) CASE_DIR_OVERRIDE="$2"; shift 2 ;;
    --prod-ns) PROD_NS="$2"; shift 2 ;;
    --ntomp) NTOMP="$2"; shift 2 ;;
    --gpu-id) GPU_ID="$2"; shift 2 ;;
    --maxwarn) MAXWARN="$2"; shift 2 ;;
    --solvent-gro) SOLVENT_GRO="$2"; shift 2 ;;
    --solvent-group) SOLVENT_GROUP="$2"; shift 2 ;;
    --positive-ion) POSITIVE_ION="$2"; shift 2 ;;
    --negative-ion) NEGATIVE_ION="$2"; shift 2 ;;
    --salt-molar) SALT_MOLAR="$2"; shift 2 ;;
    --box-distance) BOX_DISTANCE="$2"; shift 2 ;;
    --box-type) BOX_TYPE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$STATE" ]] || { usage >&2; exit 2; }

if [[ -n "${GMX:-}" ]]; then
  :
elif command -v gmx_mpi >/dev/null 2>&1; then
  GMX=gmx_mpi
elif command -v gmx >/dev/null 2>&1; then
  GMX=gmx
else
  echo "[ERROR] GROMACS not found; set GMX or activate the SAFC environment." >&2
  exit 1
fi

if [[ -n "$CASE_DIR_OVERRIDE" ]]; then
  if [[ "$CASE_DIR_OVERRIDE" = /* ]]; then
    CASE_DIR="$CASE_DIR_OVERRIDE"
  else
    CASE_DIR="$ROOT/$CASE_DIR_OVERRIDE"
  fi
else
  CASE_DIR="$ROOT/md/$STATE/replica$REPLICA"
fi
MDP_DIR="$ROOT/configs/mdp"
LOG_DIR="$CASE_DIR/logs"
mkdir -p "$LOG_DIR"
cd "$CASE_DIR"

for file in complex.gro topol.top; do
  [[ -s "$file" ]] || { echo "[ERROR] Missing prepared input: $CASE_DIR/$file" >&2; exit 1; }
done
if [[ -e .safc_md_started ]]; then
  echo "[ERROR] This case directory has already been started by run_md.sh." >&2
  echo "        Use a fresh replica directory; the script never mutates a prior run." >&2
  exit 1
fi
cp -p topol.top run.top
touch .safc_md_started
RUN_TOP="run.top"

grompp() {
  local -a args=( "$GMX" grompp "$@" )
  if [[ "$MAXWARN" -gt 0 ]]; then args+=( -maxwarn "$MAXWARN" ); fi
  "${args[@]}"
}

mdrun() {
  local name="$1"
  local -a args=( "$GMX" mdrun -deffnm "$name" -ntomp "$NTOMP" -pin on )
  if [[ -n "$GPU_ID" ]]; then
    args+=( -gpu_id "$GPU_ID" -nb gpu -pme gpu -bonded gpu -update gpu )
  fi
  "${args[@]}"
}

echo "[1/7] Box"
"$GMX" editconf -f complex.gro -o boxed.gro -c -d "$BOX_DISTANCE" -bt "$BOX_TYPE" 2>&1 | tee "$LOG_DIR/editconf.log"

echo "[2/7] Solvate"
"$GMX" solvate -cp boxed.gro -cs "$SOLVENT_GRO" -o solvated.gro -p "$RUN_TOP" 2>&1 | tee "$LOG_DIR/solvate.log"

echo "[3/7] Ions"
grompp -f "$MDP_DIR/minim.mdp" -c solvated.gro -p "$RUN_TOP" -o ions.tpr 2>&1 | tee "$LOG_DIR/grompp_ions.log"
printf '%s\n' "$SOLVENT_GROUP" | "$GMX" genion -s ions.tpr -o ionized.gro -p "$RUN_TOP" -pname "$POSITIVE_ION" -nname "$NEGATIVE_ION" -neutral -conc "$SALT_MOLAR" 2>&1 | tee "$LOG_DIR/genion.log"

echo "[4/7] Energy minimization"
grompp -f "$MDP_DIR/minim.mdp" -c ionized.gro -p "$RUN_TOP" -o minim.tpr 2>&1 | tee "$LOG_DIR/grompp_minim.log"
mdrun minim 2>&1 | tee "$LOG_DIR/mdrun_minim.log"

echo "[5/7] NVT"
grompp -f "$MDP_DIR/nvt.mdp" -c minim.gro -r minim.gro -p "$RUN_TOP" -o nvt.tpr 2>&1 | tee "$LOG_DIR/grompp_nvt.log"
mdrun nvt 2>&1 | tee "$LOG_DIR/mdrun_nvt.log"

echo "[6/7] NPT"
grompp -f "$MDP_DIR/npt.mdp" -c nvt.gro -r minim.gro -t nvt.cpt -p "$RUN_TOP" -o npt.tpr 2>&1 | tee "$LOG_DIR/grompp_npt.log"
mdrun npt 2>&1 | tee "$LOG_DIR/mdrun_npt.log"

echo "[7/7] Production ($PROD_NS ns)"
DT_PS="$(awk -F= '/^[[:space:]]*dt[[:space:]]*=/{gsub(/[[:space:]]/, "", $2); print $2; exit}' "$MDP_DIR/md.mdp")"
DT_PS="${DT_PS:-0.002}"
NSTEPS="$(python3 - "$PROD_NS" "$DT_PS" <<'PY'
import sys
ns, dt_ps = map(float, sys.argv[1:])
print(int(round(ns * 1000.0 / dt_ps)))
PY
)"
sed -E "s/^[[:space:]]*nsteps[[:space:]]*=.*/nsteps = $NSTEPS/" "$MDP_DIR/md.mdp" > md_run.mdp
grompp -f md_run.mdp -c npt.gro -t npt.cpt -p "$RUN_TOP" -o md.tpr 2>&1 | tee "$LOG_DIR/grompp_md.log"
mdrun md 2>&1 | tee "$LOG_DIR/mdrun_md.log"

echo "[done] $CASE_DIR/md.tpr, $CASE_DIR/md.xtc, and $CASE_DIR/$RUN_TOP"
