#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
STATE="${STATE:-BRAF_Type1_2FB8}"
REPLICA="${REPLICA:-1}"
MODE="${MODE:-full}"
NCPU="${NCPU:-1}"
NTOMP="${NTOMP:-8}"
GPU_ID="${GPU_ID:-}"
MAXWARN="${MAXWARN:-0}"
PROD_NS="${PROD_NS:-100}"
LAST_NS="${LAST_NS:-200}"
STEP_NS="${STEP_NS:-1}"
STABLE_WINDOW_NS="${STABLE_WINDOW_NS:-}"
STATES="${STATES:-}"
INPUT_CSV="${INPUT_CSV:-../../../data/06_safc/model_development/labeled_data/braf_chembl5145_binary_labels.csv}"
MODEL_DIR="${MODEL_DIR:-models/model_sweep}"
MODELS="${MODELS:-dnn_bce,dnn_focal,rf,extra_trees,svm,hgb,logreg}"
export SAFC_STATE_MAP="${SAFC_STATE_MAP:-configs/state_map.yaml}"

cd "$ROOT"

usage() {
  cat <<'EOF'
Usage: bash run_safc.sh <stage> [stage ...]

Stages:
  md        Run MD for STATE/REPLICA from a prepared GROMACS system
  sample    PBC repair and stable-window snapshot sampling for STATE
  select    Functional gate + pocket-RMSD representative selection
  prepare   Validate/normalize selected receptors and optional cofactors
  dock      Ensemble docking of prepared ligand PDBQTs
  features  Build 128-D protein-ligand complex features
  train     Compare DNN and sklearn heads across random/scaffold CV
  summary   Print the selected primary model
  all       Run select, prepare, dock, features, train, summary

Common overrides: STATE, STATES, REPLICA, PROD_NS, LAST_NS, STEP_NS,
STABLE_WINDOW_NS, MODE, NCPU, NTOMP, GPU_ID, MAXWARN, INPUT_CSV,
MODEL_DIR, MODELS, PYTHON, SAFC_STATE_MAP.
EOF
}

if [[ $# -eq 0 ]]; then usage; exit 2; fi

read_states() {
  "$PYTHON" - <<'PY'
import yaml
import os
cfg = yaml.safe_load(open(os.environ["SAFC_STATE_MAP"]))
print(",".join(k for k, v in cfg["states"].items() if v.get("enabled", False)))
PY
}
STATES="${STATES:-$(read_states)}"
export SAFC_REPLICA="$REPLICA"

state_value() {
  "$PYTHON" - "$STATE" "$REPLICA" "$1" <<'PY'
import sys
import os
from pathlib import Path
import yaml

state, replica, key = sys.argv[1:]
config = yaml.safe_load(Path(os.environ["SAFC_STATE_MAP"]).read_text())
value = config["states"][state]
for part in key.split("."):
    value = value[part]
if isinstance(value, str):
    value = value.format(replica=replica)
print(value)
PY
}

run() { echo "+ $*"; "$@"; }

expanded=()
for stage in "$@"; do
  if [[ "$stage" == all ]]; then
    expanded+=(select prepare dock features train summary)
  else
    expanded+=("$stage")
  fi
done

for stage in "${expanded[@]}"; do
  case "$stage" in
    md)
      case_dir="$(state_value md_dir)"
      md_args=(--state "$STATE" --replica "$REPLICA" --prod-ns "$PROD_NS" --ntomp "$NTOMP" --maxwarn "$MAXWARN")
      md_args+=(--case-dir "$case_dir")
      [[ -n "$GPU_ID" ]] && md_args+=(--gpu-id "$GPU_ID")
      run bash workflow/run_md.sh "${md_args[@]}"
      ;;
    sample)
      case_dir="$(state_value md_dir)"
      receptor_dir="$(state_value snap_dir)"
      candidate_manifest="$(state_value candidate_manifest)"
      snapshot_dir="$(dirname "$candidate_manifest")"
      receptor_selection="$(state_value receptor.gromacs_selection)"
      fit_group="$(state_value receptor.fit_group)"
      sample_args=(
        --mode "$MODE"
        --replica "$REPLICA"
        --md-subdir "$STATE"
        --tag "$STATE"
        --case-dir "$case_dir"
        --snapshot-dir "$snapshot_dir"
        --receptor-dir "$receptor_dir"
        --receptor-selection "$receptor_selection"
        --fit-group "$fit_group"
        --last-ns "$LAST_NS"
        --step-ns "$STEP_NS"
      )
      [[ -n "$STABLE_WINDOW_NS" ]] && sample_args+=(--stable-window-ns "$STABLE_WINDOW_NS")
      run bash workflow/sample_snapshots.sh "${sample_args[@]}"
      ;;
    select)
      run "$PYTHON" workflow/select_representative_states.py --mode "$MODE" --states "$STATES"
      ;;
    prepare)
      run "$PYTHON" workflow/prepare_receptors.py
      ;;
    dock)
      run "$PYTHON" workflow/ensemble_docking.py --states "$STATES" --ncpu "$NCPU" --ligand-csv "$INPUT_CSV"
      ;;
    features)
      run "$PYTHON" workflow/build_complex_features.py --max-workers "$NCPU" --internal-csv "$INPUT_CSV"
      ;;
    train)
      run "$PYTHON" workflow/train_models.py --graph-manifest graphs/manifests/graph_manifest.csv --internal-csv "$INPUT_CSV" --output-root "$MODEL_DIR" --models "$MODELS"
      ;;
    summary)
      [[ -s "$MODEL_DIR/primary_model.json" ]] || { echo "[ERROR] No primary model in $MODEL_DIR" >&2; exit 1; }
      run "$PYTHON" -m json.tool "$MODEL_DIR/primary_model.json"
      ;;
    help|-h|--help) usage ;;
    *) echo "[ERROR] Unknown stage: $stage" >&2; usage >&2; exit 2 ;;
  esac
done
