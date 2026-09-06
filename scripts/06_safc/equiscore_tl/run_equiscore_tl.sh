#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CONFIG="${CONFIG:-$REPO_ROOT/config/06_safc/equiscore_tl.yaml}"
PYTHON="${PYTHON:-python}"
PROFILE="${PROFILE:-leadopt}"
DEVICE="${DEVICE:-cpu}"
WORKERS="${WORKERS:-1}"
export DGLBACKEND="${DGLBACKEND:-pytorch}"
export PYTHONDONTWRITEBYTECODE=1

case "$PROFILE" in
  leadopt|screen) ;;
  *)
    echo "[ERROR] PROFILE must be leadopt or screen." >&2
    exit 2
    ;;
esac

if [[ "$DEVICE" != "cpu" ]]; then
  echo "[ERROR] Canonical equiscore_tl_v1 is validated only for DEVICE=cpu." >&2
  echo "A GPU run requires a separate configuration and golden contract." >&2
  exit 2
fi

CANONICAL_CONFIG="$REPO_ROOT/config/06_safc/equiscore_tl.yaml"
if [[ "$(realpath "$CONFIG")" != "$(realpath "$CANONICAL_CONFIG")" ]]; then
  echo "[ERROR] This canonical wrapper does not accept a custom CONFIG." >&2
  echo "Call the individual Python stages for an explicitly reviewed variant." >&2
  exit 2
fi

RUNTIME="$REPO_ROOT/data/06_safc/equiscore_tl_runtime"
TRAIN_MANIFEST="$RUNTIME/manifests/training_complexes.csv"
CANDIDATE_MANIFEST="$RUNTIME/manifests/candidate_complexes.csv"
TRAIN_PREPARED="$RUNTIME/pockets/training/prepared_complexes.csv"
CANDIDATE_PREPARED="$RUNTIME/pockets/candidates/prepared_complexes.csv"
TRAIN_COMPLEX_EMBEDDINGS="$RUNTIME/embeddings/training/$PROFILE/complex_embeddings.npz"
CANDIDATE_COMPLEX_EMBEDDINGS="$RUNTIME/embeddings/candidates/$PROFILE/complex_embeddings.npz"
TRAIN_LIGAND_EMBEDDINGS="$RUNTIME/embeddings/training/$PROFILE/ligand_embeddings.npz"
CANDIDATE_LIGAND_EMBEDDINGS="$RUNTIME/embeddings/candidates/$PROFILE/ligand_embeddings.npz"

usage() {
  cat <<'EOF'
Usage: run_equiscore_tl.sh STAGE [STAGE ...]

Stages:
  bootstrap             Fetch and hash-check pinned official EquiScore.
  smoke                 Run a real official graph/model pass on bundled sample data.
  manifest-training     Build the 2,570 x 50 training complex manifest.
  prepare-training      Build official ligand-pocket inputs (needs TRAINING_POSE_ROOT).
  embed-training        Extract official 128-D EquiScore graph embeddings.
  aggregate-training    Average the 50 complex embeddings per training ligand.
  train                 Train 5-repeat, 5-fold scaffold-CV BRAF heads.
  manifest-candidates   Build the 1,117 x 50 candidate complex manifest.
  prepare-candidates    Build official inputs (needs CANDIDATE_POSE_ROOT).
  embed-candidates      Extract official candidate graph embeddings.
  aggregate-candidates  Average the 50 embeddings per candidate.
  predict               Write the distinct safc_equiscore_tl_score result.
  all                   Run every stage in the order above.

Environment:
  PROFILE=leadopt|screen  Official checkpoint identity; default leadopt.
  DEVICE=cpu             Canonical validated device; GPU needs a separate contract.
  WORKERS=N              Pocket-preparation workers; default 1.
  TRAINING_POSE_ROOT=DIR Base for training manifest pose paths.
  CANDIDATE_POSE_ROOT=DIR
                         Directory containing <state>/<uid>__<receptor>.pdbqt.
  PYTHON=...             Python executable from the isolated environment.

The retained repository does not contain the 128,500 training poses.
prepare-training therefore cannot complete until those poses are regenerated
or supplied. It never substitutes the historical handcrafted 128-D features.
EOF
}

require_directory() {
  local variable_name="$1"
  local value="${!variable_name:-}"
  if [[ -z "$value" || ! -d "$value" ]]; then
    echo "[ERROR] $variable_name must name an existing directory." >&2
    exit 2
  fi
}

run_stage() {
  local stage="$1"
  case "$stage" in
    bootstrap)
      "$PYTHON" "$SCRIPT_DIR/bootstrap_upstream.py" --config "$CONFIG"
      ;;
    smoke)
      "$PYTHON" "$SCRIPT_DIR/smoke_test_official.py" \
        --config "$CONFIG" \
        --checkpoint-profile "$PROFILE" \
        --device "$DEVICE"
      ;;
    manifest-training)
      "$PYTHON" "$SCRIPT_DIR/build_complex_manifest.py" \
        --config "$CONFIG" training
      ;;
    prepare-training)
      require_directory TRAINING_POSE_ROOT
      "$PYTHON" "$SCRIPT_DIR/prepare_complexes.py" \
        --config "$CONFIG" \
        --dataset-id training \
        --manifest "$TRAIN_MANIFEST" \
        --pose-root "$TRAINING_POSE_ROOT" \
        --workers "$WORKERS" \
        --resume
      ;;
    embed-training)
      "$PYTHON" "$SCRIPT_DIR/extract_embeddings.py" \
        --config "$CONFIG" \
        --dataset-id training \
        --prepared-manifest "$TRAIN_PREPARED" \
        --checkpoint-profile "$PROFILE" \
        --device "$DEVICE"
      ;;
    aggregate-training)
      "$PYTHON" "$SCRIPT_DIR/aggregate_embeddings.py" \
        --config "$CONFIG" \
        --dataset-id training \
        --input "$TRAIN_COMPLEX_EMBEDDINGS"
      ;;
    train)
      "$PYTHON" "$SCRIPT_DIR/train_transfer_head.py" \
        --config "$CONFIG" \
        --embeddings "$TRAIN_LIGAND_EMBEDDINGS" \
        --device "$DEVICE"
      ;;
    manifest-candidates)
      "$PYTHON" "$SCRIPT_DIR/build_complex_manifest.py" \
        --config "$CONFIG" candidate
      ;;
    prepare-candidates)
      require_directory CANDIDATE_POSE_ROOT
      "$PYTHON" "$SCRIPT_DIR/prepare_complexes.py" \
        --config "$CONFIG" \
        --dataset-id candidates \
        --manifest "$CANDIDATE_MANIFEST" \
        --pose-root "$CANDIDATE_POSE_ROOT" \
        --workers "$WORKERS" \
        --resume
      ;;
    embed-candidates)
      "$PYTHON" "$SCRIPT_DIR/extract_embeddings.py" \
        --config "$CONFIG" \
        --dataset-id candidates \
        --prepared-manifest "$CANDIDATE_PREPARED" \
        --checkpoint-profile "$PROFILE" \
        --device "$DEVICE"
      ;;
    aggregate-candidates)
      "$PYTHON" "$SCRIPT_DIR/aggregate_embeddings.py" \
        --config "$CONFIG" \
        --dataset-id candidates \
        --input "$CANDIDATE_COMPLEX_EMBEDDINGS"
      ;;
    predict)
      "$PYTHON" "$SCRIPT_DIR/predict_transfer_head.py" \
        --config "$CONFIG" \
        --embeddings "$CANDIDATE_LIGAND_EMBEDDINGS" \
        --device "$DEVICE"
      ;;
    *)
      echo "[ERROR] Unknown stage: $stage" >&2
      usage >&2
      exit 2
      ;;
  esac
}

if [[ "$#" -eq 0 ]]; then
  usage
  exit 2
fi

stages=("$@")
if [[ "$#" -eq 1 && "$1" == "all" ]]; then
  stages=(
    bootstrap
    smoke
    manifest-training
    prepare-training
    embed-training
    aggregate-training
    train
    manifest-candidates
    prepare-candidates
    embed-candidates
    aggregate-candidates
    predict
  )
fi
for stage in "${stages[@]}"; do
  echo "[SAFC-EquiScore-TL] stage=$stage profile=$PROFILE"
  run_stage "$stage"
done
