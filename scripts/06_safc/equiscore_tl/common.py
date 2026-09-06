#!/usr/bin/env python3
"""Shared contracts and provenance helpers for the true EquiScore-TL backend."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "config/06_safc/equiscore_tl.yaml"
ADAPTER_SOURCE_FILES = (
    "aggregate_embeddings.py",
    "build_complex_manifest.py",
    "common.py",
    "extract_embeddings.py",
    "head_model.py",
    "predict_transfer_head.py",
    "prepare_complexes.py",
    "smoke_test_official.py",
    "train_transfer_head.py",
)
STATUS_ORDER = (
    "implementation_only",
    "smoke_validated",
    "cv_recomputed",
    "candidate_scoring_recomputed",
    "paper_result",
)
SAFE_ID = re.compile(r"^[A-Za-z0-9_.:+-]+$")
BYTECODE_STATUS = re.compile(r"^\?\? (?:[^/]+/)*__pycache__/[^/]+\.pyc$")


def load_config(path: str | Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"Configuration is not a mapping: {config_path}")
    validate_config_contract(config)
    return config, config_path


def validate_config_contract(config: dict[str, Any]) -> None:
    """Reject declarative settings that this version does not implement."""
    fixed = {
        ("schema_version",): 1,
        ("backend", "id"): "equiscore_tl_v1",
        ("backend", "score_column"): "safc_equiscore_tl_score",
        ("backend", "frozen_backbone"): True,
        ("upstream", "repository"): (
            "https://github.com/Intelligent-Drug-Discovery-Lab/EquiScore.git"
        ),
        ("upstream", "revision"): "8b2a9289cf7d181fa49de6ac6712260e8c500c4a",
        ("upstream", "checkout_dir"): ".third_party/EquiScore",
        ("upstream", "license"): "MIT",
        ("upstream", "checkpoint_environment", "repository"): (
            "https://github.com/TeletcheaLab/CADD-EquiScore.git"
        ),
        ("upstream", "checkpoint_environment", "revision"): (
            "15a13585cb650c2d0288e4e51fb100a5076b5f8c"
        ),
        ("upstream", "checkpoint_environment", "path"): "environment.yaml",
        ("upstream", "checkpoint_environment", "sha256"): (
            "b2fa97a75f8b82b555e9da2a7d9555a4df7892ffae5d3b15ed89c3694e81a507"
        ),
        ("upstream", "checkpoint_environment", "prolif"): "1.0.0",
        ("upstream", "checkpoint_environment", "evidence"): (
            "exact_checkpoint_sha256_pair"
        ),
        ("upstream", "checkpoint_environment", "checkpoints", "leadopt", "path"): (
            "workdir/official_weight/save_best_f1_model_LeadOpt.pt"
        ),
        ("upstream", "checkpoint_environment", "checkpoints", "leadopt", "sha256"): (
            "c6b16a457917c33fc1be963108aac93b548f1f78f8c3be534c2f3e04dbd328ba"
        ),
        ("upstream", "checkpoint_environment", "checkpoints", "screen", "path"): (
            "workdir/official_weight/save_best_f1_model_screen.pt"
        ),
        ("upstream", "checkpoint_environment", "checkpoints", "screen", "sha256"): (
            "d4367bb73686b2363e238abb778fab55e2924458ec1ced561072bd82f711695d"
        ),
        ("upstream", "checkpoint_profile"): "leadopt",
        ("upstream", "checkpoints", "leadopt", "sha256"): (
            "c6b16a457917c33fc1be963108aac93b548f1f78f8c3be534c2f3e04dbd328ba"
        ),
        ("upstream", "checkpoints", "screen", "sha256"): (
            "d4367bb73686b2363e238abb778fab55e2924458ec1ced561072bd82f711695d"
        ),
        ("inputs", "label_source"): "retained_binary_label",
        ("inputs", "label_threshold"): None,
        ("inputs", "receptor_ensemble"): (
            "data/06_safc/braf_application/receptor_ensemble/"
            "selected_receptors_with_boxes.csv"
        ),
        ("inputs", "training_complex_manifest"): (
            "data/06_safc/equiscore_tl_runtime/manifests/training_complexes.csv"
        ),
        ("inputs", "candidate_complex_manifest"): (
            "data/06_safc/equiscore_tl_runtime/manifests/candidate_complexes.csv"
        ),
        ("inputs", "labels"): (
            "data/06_safc/model_development/labeled_data/"
            "braf_chembl5145_binary_labels.csv"
        ),
        ("inputs", "candidate_metadata"): (
            "data/06_safc/braf_application/generated_candidates/input_manifest.csv"
        ),
        ("inputs", "training_docking_records"): (
            "data/06_safc/model_development/docking_records/"
            "braf_3state_vina_scores.csv.gz"
        ),
        ("inputs", "candidate_pose_pattern"): (
            "{state_arm}/{ligand_id}__{receptor_id}.pdbqt"
        ),
        ("inputs", "expected_receptors_per_ligand"): 50,
        ("preprocessing", "pocket_cutoff_angstrom"): 8.0,
        ("preprocessing", "pose_topology_source"): "canonical_smiles",
        ("preprocessing", "require_identity_check"): True,
        ("preprocessing", "ifp_error_policy"): "fail",
        ("preprocessing", "zero_ifp_policy"): "allow_and_record",
        ("preprocessing", "allow_partial"): False,
        ("encoder", "representation"): "ligand_masked_weight_and_sum",
        ("encoder", "embedding_dimension"): 128,
        ("encoder", "n_graph_layer"): 2,
        ("encoder", "geometric_cutoff_angstrom"): 5.5,
        ("encoder", "n_FC_layer"): 4,
        ("encoder", "d_FC_layer"): 256,
        ("encoder", "n_in_feature"): 128,
        ("encoder", "n_out_feature"): 128,
        ("encoder", "ffn_size"): 280,
        ("encoder", "dropout_rate"): 0.1,
        ("encoder", "attention_dropout_rate"): 0.1,
        ("encoder", "head_size"): 8,
        ("encoder", "pos_enc_dim"): 16,
        ("encoder", "edge_dim"): 64,
        ("encoder", "layer_norm"): True,
        ("encoder", "graph_norm"): True,
        ("encoder", "residual"): True,
        ("encoder", "edge_bias"): True,
        ("encoder", "rel_3d_pos_bias"): True,
        ("encoder", "in_degree_bias"): True,
        ("encoder", "virtual_aromatic_atom"): True,
        ("encoder", "fingerprintEdge"): True,
        ("encoder", "FP"): True,
        ("encoder", "rel_pos_bias"): False,
        ("encoder", "lap_pos_enc"): False,
        ("encoder", "pred_mode"): "ligand",
        ("aggregation", "method"): "mean_all_conformations",
        ("aggregation", "require_complete_ensemble"): True,
        ("transfer_head", "architecture"): [128, 64, 32, 1],
        ("transfer_head", "loss"): "binary_cross_entropy_with_logits",
        ("transfer_head", "optimizer"): "Adam",
        ("transfer_head", "split"): "bemis_murcko_scaffold",
        ("transfer_head", "scaler"): ("minmax_over_training_complexes_fold_only"),
        ("transfer_head", "decision_threshold"): 0.5,
        ("runtime", "device"): "cpu",
        ("runtime", "data_dir"): "data/06_safc/equiscore_tl_runtime",
        ("runtime", "result_dir"): "result/06_safc/equiscore_tl_runtime",
    }
    for keys, expected in fixed.items():
        value: Any = config
        try:
            for key in keys:
                value = value[key]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Configuration is missing {'.'.join(keys)}") from exc
        if value != expected:
            raise ValueError(
                f"Unsupported {'.'.join(keys)}={value!r}; expected {expected!r}"
            )
    status = config.get("backend", {}).get("status")
    if status not in STATUS_ORDER:
        raise ValueError(f"Unsupported backend.status={status!r}")
    for profile, checkpoint in config["upstream"]["checkpoints"].items():
        evidence = config["upstream"]["checkpoint_environment"]["checkpoints"].get(
            profile
        )
        if evidence is None or evidence["sha256"] != checkpoint["sha256"]:
            raise ValueError(
                f"Checkpoint-lineage evidence differs from profile {profile!r}"
            )


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def record_path(value: str | Path) -> str:
    """Return a portable provenance label without leaking a machine path."""
    path = Path(value).expanduser().resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return f"external:{path.name}"


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_source_sha256() -> str:
    """Fingerprint every local module that can change scientific outputs."""
    source_dir = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for filename in ADAPTER_SOURCE_FILES:
        path = source_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"EquiScore-TL adapter source is missing: {path}")
        digest.update(filename.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def runtime_versions() -> dict[str, str]:
    """Return versions that can change molecule, graph, or model semantics."""
    distributions = {
        "biopython": "biopython",
        "dgl": "dgl",
        "mdanalysis": "MDAnalysis",
        "numpy": "numpy",
        "pandas": "pandas",
        "prolif": "prolif",
        "rdkit": "rdkit",
        "scikit_learn": "scikit-learn",
        "scipy": "scipy",
        "torch": "torch",
    }
    versions = {"python": platform.python_version()}
    for label, distribution in distributions.items():
        try:
            versions[label] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[label] = "not-installed"
    return versions


def require_reference_runtime(config: dict[str, Any]) -> dict[str, str]:
    observed = runtime_versions()
    expected = config["smoke_reference"]["runtime_versions"]
    if observed != expected:
        raise RuntimeError(
            "Scientific runtime differs from the pinned EquiScore-TL reference: "
            f"expected={expected}, found={observed}"
        )
    return observed


def require_reference_device(config: dict[str, Any], device: str) -> str:
    expected = str(config["runtime"]["device"])
    if device != expected:
        raise RuntimeError(
            "This canonical EquiScore-TL contract is validated only for "
            f"device={expected!r}; received {device!r}. A GPU run requires a "
            "separate configuration and golden numerical contract."
        )
    return expected


def atomic_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(destination)


def safe_identifier(value: object, field: str = "identifier") -> str:
    text = str(value)
    if not text or not SAFE_ID.fullmatch(text):
        raise ValueError(f"{field} must match {SAFE_ID.pattern}; received {text!r}")
    return text


def require_columns(
    columns: Iterable[str], required: Iterable[str], source: Path
) -> None:
    missing = sorted(set(required) - set(columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def checkpoint_spec(
    config: dict[str, Any], profile: str | None = None
) -> dict[str, Any]:
    upstream = config["upstream"]
    selected = profile or upstream["checkpoint_profile"]
    try:
        spec = dict(upstream["checkpoints"][selected])
    except KeyError as exc:
        raise ValueError(f"Unknown EquiScore checkpoint profile: {selected!r}") from exc
    spec["profile"] = selected
    spec["path"] = repo_path(upstream["checkout_dir"]) / spec["path"]
    return spec


def verify_upstream(
    config: dict[str, Any],
    profile: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    upstream = config["upstream"]
    checkout = repo_path(upstream["checkout_dir"])
    if not (checkout / ".git").is_dir():
        raise FileNotFoundError(
            f"EquiScore checkout not found at {checkout}. Run bootstrap_upstream.py."
        )
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != upstream["revision"]:
        raise RuntimeError(
            f"EquiScore revision mismatch: expected {upstream['revision']}, found {head}"
        )
    origin = subprocess.run(
        ["git", "-C", str(checkout), "remote", "get-url", "origin"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if origin != upstream["repository"]:
        raise RuntimeError(
            "EquiScore origin mismatch: "
            f"expected {upstream['repository']}, found {origin}"
        )
    status_lines = subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if status_lines:
        raise RuntimeError(
            "EquiScore checkout contains tracked or untracked modifications; "
            "refusing to label executed code as the pinned official revision: "
            + "; ".join(status_lines[:10])
        )
    if not (checkout / "LICENSE").is_file():
        raise RuntimeError(f"EquiScore LICENSE is missing from {checkout}")

    spec = checkpoint_spec(config, profile)
    weight_path = Path(spec["path"])
    if not weight_path.is_file():
        raise FileNotFoundError(f"Official checkpoint not found: {weight_path}")
    observed = sha256_file(weight_path)
    if observed != spec["sha256"]:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch for {weight_path}: "
            f"expected {spec['sha256']}, found {observed}"
        )
    return checkout, spec


def equiscore_namespace(config: dict[str, Any]) -> argparse.Namespace:
    encoder = config["encoder"]
    values = {
        "model": "EquiScore",
        "test": True,
        "pred_mode": encoder["pred_mode"],
        "n_graph_layer": int(encoder["n_graph_layer"]),
        "threshold": float(encoder["geometric_cutoff_angstrom"]),
        "n_FC_layer": int(encoder["n_FC_layer"]),
        "d_FC_layer": int(encoder["d_FC_layer"]),
        "n_in_feature": int(encoder["n_in_feature"]),
        "n_out_feature": int(encoder["n_out_feature"]),
        "ffn_size": int(encoder["ffn_size"]),
        "dropout_rate": float(encoder["dropout_rate"]),
        "attention_dropout_rate": float(encoder["attention_dropout_rate"]),
        "head_size": int(encoder["head_size"]),
        "pos_enc_dim": int(encoder["pos_enc_dim"]),
        "edge_dim": int(encoder["edge_dim"]),
        "layer_norm": bool(encoder["layer_norm"]),
        "graph_norm": bool(encoder["graph_norm"]),
        "residual": bool(encoder["residual"]),
        "edge_bias": bool(encoder["edge_bias"]),
        "rel_3d_pos_bias": bool(encoder["rel_3d_pos_bias"]),
        "in_degree_bias": bool(encoder["in_degree_bias"]),
        "virtual_aromatic_atom": bool(encoder["virtual_aromatic_atom"]),
        "fingerprintEdge": bool(encoder["fingerprintEdge"]),
        "FP": bool(encoder["FP"]),
        "rel_pos_bias": bool(encoder["rel_pos_bias"]),
        "lap_pos_enc": bool(encoder["lap_pos_enc"]),
        "loss_fn": "cross_entry",
        "N_atom_features": 39,
    }
    return argparse.Namespace(**values)


def provenance(
    config: dict[str, Any],
    config_path: Path,
    checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "backend_status": config["backend"]["status"],
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "adapter_source_sha256": adapter_source_sha256(),
        "label_source": config["inputs"]["label_source"],
        "label_column": config["inputs"]["label_column"],
        "label_threshold": config["inputs"]["label_threshold"],
        "representation": config["encoder"]["representation"],
        "embedding_dimension": config["encoder"]["embedding_dimension"],
        "upstream_repository": config["upstream"]["repository"],
        "upstream_revision": config["upstream"]["revision"],
        "upstream_license": config["upstream"]["license"],
        "checkpoint_environment_repository": config["upstream"][
            "checkpoint_environment"
        ]["repository"],
        "checkpoint_environment_revision": config["upstream"]["checkpoint_environment"][
            "revision"
        ],
        "checkpoint_environment_sha256": config["upstream"]["checkpoint_environment"][
            "sha256"
        ],
        "frozen_backbone": config["backend"]["frozen_backbone"],
        "runtime_versions": runtime_versions(),
    }
    if checkpoint:
        payload.update(
            {
                "checkpoint_profile": checkpoint["profile"],
                "checkpoint_sha256": checkpoint["sha256"],
                "checkpoint_role": checkpoint["role"],
            }
        )
    return payload


def set_status(
    status_path: str | Path,
    new_status: str,
    details: dict[str, Any],
    *,
    invalidate_downstream: bool = False,
) -> None:
    if new_status not in STATUS_ORDER:
        raise ValueError(f"Unknown status {new_status!r}")
    path = Path(status_path)
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        old_status = previous.get("status", "implementation_only")
        same_config = previous.get("config_sha256") == details.get("config_sha256")
        if (
            STATUS_ORDER.index(new_status) < STATUS_ORDER.index(old_status)
            and same_config
            and not invalidate_downstream
        ):
            return
    payload = {**details, "schema_version": 1, "status": new_status}
    if invalidate_downstream:
        payload["downstream_stale"] = True
    atomic_json(path, payload)
