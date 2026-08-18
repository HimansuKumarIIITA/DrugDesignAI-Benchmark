#!/usr/bin/env bash
# Run endpoint MM/GBSA or MM/PBSA analysis for a completed GROMACS complex MD run.
#
# Requires gmx_MMPBSA in PATH, plus the AmberTools dependencies it uses.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CASE_DIR=""
GMX="${GMX:-}"
GMXMMPBSA="${GMXMMPBSA:-gmx_MMPBSA}"
PYTHON="${PYTHON:-python3}"
TPR="md.tpr"
XTC="md.xtc"
TOP=""
INDEX=""
OUT_DIR="analysis/binding_energy"
METHOD="gb"
START_PS=""
END_PS=""
INTERVAL_PS=""
RECEPTOR_GROUP=""
LIGAND_GROUP=""
FIT_GROUP=""
TEMPERATURE_K="300"
SALT_MOLAR="0.150"
PBRADII="3"

usage() {
  cat <<'EOF'
Usage:
  bash analysis/binding_energy.sh <case_dir> \
    --receptor-group <name> --ligand-group <name> [options]

Required:
  <case_dir>               Completed GROMACS complex MD run
  --receptor-group <name>  Exact receptor group in the source index
  --ligand-group <name>    Exact ligand group in the source index

Options:
  --gmx <cmd>               GROMACS command (default: gmx then gmx_mpi, or $GMX)
  --gmx-mmpbsa <cmd>        gmx_MMPBSA command (default: gmx_MMPBSA, or $GMXMMPBSA)
  --python <cmd>             Python command (default: python3, or $PYTHON)
  --tpr <file>               Source TPR, absolute or relative to case_dir (default: md.tpr)
  --xtc <file>               Source trajectory, absolute or relative to case_dir (default: md.xtc)
  --top <file>               Topology, absolute or relative to case_dir
                             (default: run.top when present, then topol.top)
  --index <file>             Source index; otherwise generated from the TPR
  --out-dir <dir>            Output directory, absolute or relative to case_dir
                             (default: analysis/binding_energy)
  --method <gb|pb|both>      Endpoint method (default: gb)
  --start-ps <ps>            First source-trajectory time to retain
  --end-ps <ps>              Last source-trajectory time to retain
  --interval-ps <ps>         Explicit output spacing; also enables a relative-time plot axis
  --fit-group <name>         Fit group in the source index (default: receptor group)
  --temperature-k <K>        Temperature passed to gmx_MMPBSA (default: 300)
  --salt-molar <M>           GB/PB salt concentration in mol/L (default: 0.150)
  --pbradii <integer>        gmx_MMPBSA PBRadii selection (default: 3)
  -h, --help                 Show this help

The source trajectory is never passed directly to gmx_MMPBSA. This script
constructs a complex-only TPR/index and a whole -> nojump -> cluster/center ->
rot+trans-fitted complex trajectory, then validates that trajectory with
`gmx check`.

Example:
  bash analysis/binding_energy.sh md/state_a/replica1 \
    --method gb --start-ps 50000 --interval-ps 100 \
    --receptor-group Receptor --ligand-group LIG --fit-group Backbone
EOF
  exit "${1:-1}"
}

error() {
  echo "[ERROR] $*" >&2
  exit 1
}

require_value() {
  local option="$1"
  local value="${2:-}"
  [[ -n "$value" ]] || error "$option requires a value"
}

case_path() {
  local path="$1"
  if [[ "$path" = /* ]]; then
    printf '%s\n' "$path"
  else
    printf '%s/%s\n' "$CASE_DIR" "$path"
  fi
}

is_nonnegative_number() {
  [[ "$1" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]]
}

is_positive_number() {
  is_nonnegative_number "$1" && awk -v value="$1" 'BEGIN { exit !(value > 0) }'
}

if [[ $# -lt 1 ]]; then
  usage
fi

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage 0
fi

CASE_DIR="$1"
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gmx) require_value "$1" "${2:-}"; GMX="$2"; shift 2 ;;
    --gmx-mmpbsa) require_value "$1" "${2:-}"; GMXMMPBSA="$2"; shift 2 ;;
    --python) require_value "$1" "${2:-}"; PYTHON="$2"; shift 2 ;;
    --tpr) require_value "$1" "${2:-}"; TPR="$2"; shift 2 ;;
    --xtc) require_value "$1" "${2:-}"; XTC="$2"; shift 2 ;;
    --top) require_value "$1" "${2:-}"; TOP="$2"; shift 2 ;;
    --index) require_value "$1" "${2:-}"; INDEX="$2"; shift 2 ;;
    --out-dir) require_value "$1" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
    --method) require_value "$1" "${2:-}"; METHOD="$2"; shift 2 ;;
    --start-ps) require_value "$1" "${2:-}"; START_PS="$2"; shift 2 ;;
    --end-ps) require_value "$1" "${2:-}"; END_PS="$2"; shift 2 ;;
    --interval-ps) require_value "$1" "${2:-}"; INTERVAL_PS="$2"; shift 2 ;;
    --receptor-group) require_value "$1" "${2:-}"; RECEPTOR_GROUP="$2"; shift 2 ;;
    --ligand-group) require_value "$1" "${2:-}"; LIGAND_GROUP="$2"; shift 2 ;;
    --fit-group) require_value "$1" "${2:-}"; FIT_GROUP="$2"; shift 2 ;;
    --temperature-k) require_value "$1" "${2:-}"; TEMPERATURE_K="$2"; shift 2 ;;
    --salt-molar) require_value "$1" "${2:-}"; SALT_MOLAR="$2"; shift 2 ;;
    --pbradii) require_value "$1" "${2:-}"; PBRADII="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) error "Unknown argument: $1" ;;
  esac
done

[[ -n "$RECEPTOR_GROUP" ]] || error "--receptor-group is required; no receptor group is inferred"
[[ -n "$LIGAND_GROUP" ]] || error "--ligand-group is required; no ligand or 'Other' fallback is used"
[[ "$RECEPTOR_GROUP" != "$LIGAND_GROUP" ]] || error "Receptor and ligand groups must be different"
FIT_GROUP="${FIT_GROUP:-$RECEPTOR_GROUP}"

case "$METHOD" in
  gb) METHOD_TAG="MMGBSA"; INPUT_TAG="mmgbsa" ;;
  pb) METHOD_TAG="MMPBSA"; INPUT_TAG="mmpbsa" ;;
  both) METHOD_TAG="MMGBSA_MMPBSA"; INPUT_TAG="mmgbsa_mmpbsa" ;;
  *) error "--method must be one of: gb, pb, both" ;;
esac

[[ -d "$CASE_DIR" ]] || error "Case directory not found: $CASE_DIR"
CASE_DIR="$(cd "$CASE_DIR" && pwd)"
if [[ -z "$TOP" ]]; then
  if [[ -s "$CASE_DIR/run.top" ]]; then TOP="run.top"; else TOP="topol.top"; fi
fi
TPR_PATH="$(case_path "$TPR")"
XTC_PATH="$(case_path "$XTC")"
TOP_PATH="$(case_path "$TOP")"
INDEX_PATH=""
if [[ -n "$INDEX" ]]; then
  INDEX_PATH="$(case_path "$INDEX")"
fi
if [[ "$OUT_DIR" = /* ]]; then
  OUT_PATH="$OUT_DIR"
else
  OUT_PATH="$CASE_DIR/$OUT_DIR"
fi
mkdir -p "$OUT_PATH"
OUT_PATH="$(cd "$OUT_PATH" && pwd)"

for path in "$TPR_PATH" "$XTC_PATH" "$TOP_PATH"; do
  [[ -s "$path" ]] || error "Required file missing or empty: $path"
done
if [[ -n "$INDEX_PATH" ]]; then
  [[ -s "$INDEX_PATH" ]] || error "Index file missing or empty: $INDEX_PATH"
fi

if [[ -z "$GMX" ]]; then
  if command -v gmx >/dev/null 2>&1; then
    GMX="gmx"
  elif command -v gmx_mpi >/dev/null 2>&1; then
    GMX="gmx_mpi"
  else
    error "GROMACS command not found (tried gmx and gmx_mpi)"
  fi
fi
command -v "$GMX" >/dev/null 2>&1 || error "GROMACS command not found: $GMX"
command -v "$GMXMMPBSA" >/dev/null 2>&1 || {
  echo "[ERROR] gmx_MMPBSA command not found: $GMXMMPBSA" >&2
  echo "        Install or activate gmx_MMPBSA and AmberTools, then rerun." >&2
  exit 1
}
command -v "$PYTHON" >/dev/null 2>&1 || error "Python command not found: $PYTHON"

if [[ -n "$START_PS" ]]; then
  is_nonnegative_number "$START_PS" || error "--start-ps must be a non-negative number"
fi
if [[ -n "$END_PS" ]]; then
  is_nonnegative_number "$END_PS" || error "--end-ps must be a non-negative number"
fi
if [[ -n "$INTERVAL_PS" ]]; then
  is_positive_number "$INTERVAL_PS" || error "--interval-ps must be greater than zero"
fi
is_positive_number "$TEMPERATURE_K" || error "--temperature-k must be greater than zero"
is_nonnegative_number "$SALT_MOLAR" || error "--salt-molar must be a non-negative number"
[[ "$PBRADII" =~ ^[1-9][0-9]*$ ]] || error "--pbradii must be a positive integer"
if [[ -n "$START_PS" && -n "$END_PS" ]]; then
  awk -v start="$START_PS" -v end="$END_PS" 'BEGIN { exit !(start <= end) }' ||
    error "--start-ps must not exceed --end-ps"
fi

SOURCE_INDEX="$INDEX_PATH"
if [[ -z "$SOURCE_INDEX" ]]; then
  SOURCE_INDEX="$OUT_PATH/source_groups.ndx"
  printf 'q\n' | "$GMX" make_ndx -f "$TPR_PATH" -o "$SOURCE_INDEX" \
    >"$OUT_PATH/make_source_index.log" 2>&1
fi

COMPLEX_INDEX="$OUT_PATH/endpoint_groups.ndx"
RUNTIME_INDEX="$OUT_PATH/endpoint_groups_runtime.ndx"
"$PYTHON" - "$SOURCE_INDEX" "$RECEPTOR_GROUP" "$LIGAND_GROUP" "$FIT_GROUP" \
  "$COMPLEX_INDEX" "$RUNTIME_INDEX" >"$OUT_PATH/group_validation.txt" <<'PY_INDEX'
from __future__ import annotations

import re
import sys
from pathlib import Path

source, receptor_name, ligand_name, fit_name, output, runtime = sys.argv[1:]


def fail(message: str) -> None:
    raise SystemExit(f"[ERROR] {message}")


def read_index(path: Path) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    current: str | None = None
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"\[\s*(.*?)\s*\]", line)
        if match:
            current = match.group(1)
            if not current:
                fail(f"empty group name at {path}:{line_number}")
            if current in groups:
                fail(f"duplicate index group {current!r} in {path}")
            groups[current] = []
            continue
        if current is None:
            fail(f"atom indices before the first group at {path}:{line_number}")
        try:
            groups[current].extend(int(token) for token in line.split())
        except ValueError:
            fail(f"invalid atom index at {path}:{line_number}")
    return groups


def validate_group(groups: dict[str, list[int]], name: str, role: str) -> list[int]:
    if name not in groups:
        available = ", ".join(groups) or "<none>"
        fail(f"{role} group {name!r} not found in {source}; available groups: {available}")
    atoms = groups[name]
    if not atoms:
        fail(f"{role} group {name!r} is empty")
    if any(atom < 1 for atom in atoms):
        fail(f"{role} group {name!r} contains a non-positive atom index")
    if len(atoms) != len(set(atoms)):
        fail(f"{role} group {name!r} contains duplicate atom indices")
    return atoms


def write_index(path: Path, groups: list[tuple[str, list[int]]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for name, atoms in groups:
            handle.write(f"[ {name} ]\n")
            for offset in range(0, len(atoms), 15):
                handle.write(" ".join(str(atom) for atom in atoms[offset : offset + 15]))
                handle.write("\n")


groups = read_index(Path(source))
receptor = validate_group(groups, receptor_name, "receptor")
ligand = validate_group(groups, ligand_name, "ligand")
fit = validate_group(groups, fit_name, "fit")

receptor_set = set(receptor)
ligand_set = set(ligand)
overlap = receptor_set & ligand_set
if overlap:
    fail(f"receptor and ligand groups overlap by {len(overlap)} atom(s)")
if not set(fit).issubset(receptor_set):
    fail("fit group must be a subset of the receptor group")

# Preserve original TPR atom order in the complex, including receptors made of
# multiple non-contiguous components (for example protein plus a cofactor).
complex_atoms = sorted(receptor_set | ligand_set)
position = {atom: index for index, atom in enumerate(complex_atoms, 1)}
runtime_receptor = [position[atom] for atom in receptor]
runtime_ligand = [position[atom] for atom in ligand]
runtime_fit = [position[atom] for atom in fit]
runtime_complex = list(range(1, len(complex_atoms) + 1))

write_index(
    Path(output),
    [
        ("SAFC_Receptor", receptor),
        ("SAFC_Ligand", ligand),
        ("SAFC_Fit", fit),
        ("SAFC_Complex", complex_atoms),
    ],
)
write_index(
    Path(runtime),
    [
        ("SAFC_Receptor", runtime_receptor),
        ("SAFC_Ligand", runtime_ligand),
        ("SAFC_Fit", runtime_fit),
        ("SAFC_Complex", runtime_complex),
    ],
)

print(f"source_index={Path(source).resolve()}")
print(f"receptor_group={receptor_name!r} atoms={len(receptor)}")
print(f"ligand_group={ligand_name!r} atoms={len(ligand)}")
print(f"fit_group={fit_name!r} atoms={len(fit)}")
print(f"complex_atoms={len(complex_atoms)}")
print("runtime_group_ids=receptor:0 ligand:1 fit:2 complex:3")
PY_INDEX

COMPLEX_TPR="$OUT_PATH/endpoint_complex.tpr"
WHOLE_XTC="$OUT_PATH/endpoint_complex_whole.xtc"
NOJUMP_XTC="$OUT_PATH/endpoint_complex_nojump.xtc"
CENTERED_XTC="$OUT_PATH/endpoint_complex_centered.xtc"
FITTED_XTC="$OUT_PATH/endpoint_complex_fitted_noPBC.xtc"

printf '3\n' | "$GMX" convert-tpr -s "$TPR_PATH" -n "$COMPLEX_INDEX" -o "$COMPLEX_TPR" \
  2>&1 | tee "$OUT_PATH/convert_complex_tpr.log"

TIME_ARGS=()
[[ -n "$START_PS" ]] && TIME_ARGS+=(-b "$START_PS")
[[ -n "$END_PS" ]] && TIME_ARGS+=(-e "$END_PS")
STRIDE_ARGS=()
[[ -n "$INTERVAL_PS" ]] && STRIDE_ARGS+=(-dt "$INTERVAL_PS")

printf '3\n' | "$GMX" trjconv -s "$TPR_PATH" -f "$XTC_PATH" -n "$COMPLEX_INDEX" \
  -o "$WHOLE_XTC" -pbc whole "${TIME_ARGS[@]}" \
  2>&1 | tee "$OUT_PATH/trjconv_whole.log"

printf '3\n' | "$GMX" trjconv -s "$COMPLEX_TPR" -f "$WHOLE_XTC" -n "$RUNTIME_INDEX" \
  -o "$NOJUMP_XTC" -pbc nojump \
  2>&1 | tee "$OUT_PATH/trjconv_nojump.log"

printf '3\n3\n3\n' | "$GMX" trjconv -s "$COMPLEX_TPR" -f "$NOJUMP_XTC" -n "$RUNTIME_INDEX" \
  -o "$CENTERED_XTC" -pbc cluster -center \
  2>&1 | tee "$OUT_PATH/trjconv_cluster_center.log"

printf '2\n3\n' | "$GMX" trjconv -s "$COMPLEX_TPR" -f "$CENTERED_XTC" -n "$RUNTIME_INDEX" \
  -o "$FITTED_XTC" -fit rot+trans "${STRIDE_ARGS[@]}" \
  2>&1 | tee "$OUT_PATH/trjconv_fit.log"

[[ -s "$FITTED_XTC" ]] || error "Prepared fitted/no-PBC trajectory was not created"
"$GMX" check -f "$FITTED_XTC" >"$OUT_PATH/prepared_trajectory_check.log" 2>&1 ||
  error "gmx check rejected the prepared trajectory; see $OUT_PATH/prepared_trajectory_check.log"

INPUT_FILE="$OUT_PATH/${INPUT_TAG}.in"
{
  cat <<EOF
&general
  sys_name="SAFC_endpoint_complex",
  PBRadii=$PBRADII,
  temperature=$TEMPERATURE_K,
  keep_files=1,
/
EOF
  if [[ "$METHOD" == "gb" || "$METHOD" == "both" ]]; then
    cat <<EOF
&gb
  igb=5,
  saltcon=$SALT_MOLAR,
/
EOF
  fi
  if [[ "$METHOD" == "pb" || "$METHOD" == "both" ]]; then
    cat <<EOF
&pb
  istrng=$SALT_MOLAR,
  fillratio=4.0,
  radiopt=0,
/
EOF
  fi
} >"$INPUT_FILE"

RESULT_DAT="$OUT_PATH/FINAL_RESULTS_${METHOD_TAG}.dat"
RESULT_CSV="$OUT_PATH/FINAL_RESULTS_${METHOD_TAG}.csv"
ARGS=(
  -O
  -i "$INPUT_FILE"
  -cs "$COMPLEX_TPR"
  -ci "$RUNTIME_INDEX"
  -cg 0 1
  -ct "$FITTED_XTC"
  -cp "$TOP_PATH"
  -o "$RESULT_DAT"
  -eo "$RESULT_CSV"
  -nogui
)

SETTINGS_FILE="$OUT_PATH/run_settings.txt"
{
  echo "analysis=endpoint_effective_delta_total"
  echo "entropy_included=false"
  echo "method=$METHOD"
  echo "source_tpr=$TPR_PATH"
  echo "source_trajectory=$XTC_PATH"
  echo "prepared_trajectory=$FITTED_XTC"
  echo "source_index=$SOURCE_INDEX"
  echo "receptor_group=$RECEPTOR_GROUP"
  echo "ligand_group=$LIGAND_GROUP"
  echo "fit_group=$FIT_GROUP"
  echo "start_ps=${START_PS:-source_start}"
  echo "end_ps=${END_PS:-source_end}"
  echo "interval_ps=${INTERVAL_PS:-not_explicit}"
  echo "temperature_k=$TEMPERATURE_K"
  echo "salt_molar=$SALT_MOLAR"
  echo "pbradii=$PBRADII"
} >"$SETTINGS_FILE"

echo "case_dir:           $CASE_DIR"
echo "receptor_group:     $RECEPTOR_GROUP (runtime id 0)"
echo "ligand_group:       $LIGAND_GROUP (runtime id 1)"
echo "fit_group:          $FIT_GROUP (runtime id 2)"
echo "method:             $METHOD"
echo "temperature_k:      $TEMPERATURE_K"
echo "salt_molar:         $SALT_MOLAR"
echo "pbradii:            $PBRADII"
echo "prepared_trajectory: $FITTED_XTC"
echo "out_dir:            $OUT_PATH"
echo "+ $GMXMMPBSA ${ARGS[*]}"

# ParmEd resolves relative topology includes from the working directory. Run
# next to topol.top instead of creating force-field symlinks in the case/output.
(
  cd "$(dirname "$TOP_PATH")"
  "$GMXMMPBSA" "${ARGS[@]}"
) 2>&1 | tee "$OUT_PATH/gmx_MMPBSA.log"

echo "wrote $RESULT_DAT"
echo "wrote $RESULT_CSV"
echo "Interpret TOTAL as an endpoint/effective ΔTOTAL estimate; entropy is not included."

PLOT_SCRIPT="$ROOT/plot_binding_energy.py"
if [[ -f "$PLOT_SCRIPT" ]]; then
  PLOT_TIME_ARGS=()
  [[ -n "$INTERVAL_PS" ]] && PLOT_TIME_ARGS+=(--frame-interval-ps "$INTERVAL_PS")
  case "$METHOD" in
    gb)
      "$PYTHON" "$PLOT_SCRIPT" "$RESULT_CSV" --method MMGBSA --prefix gbsa \
        "${PLOT_TIME_ARGS[@]}" 2>&1 | tee "$OUT_PATH/plot_mmgbsa.log"
      ;;
    pb)
      "$PYTHON" "$PLOT_SCRIPT" "$RESULT_CSV" --method MMPBSA --prefix pbsa \
        "${PLOT_TIME_ARGS[@]}" 2>&1 | tee "$OUT_PATH/plot_mmpbsa.log"
      ;;
    both)
      echo "Combined GB/PB CSV written; plot each Delta Energy Terms block separately if needed."
      ;;
  esac
fi
