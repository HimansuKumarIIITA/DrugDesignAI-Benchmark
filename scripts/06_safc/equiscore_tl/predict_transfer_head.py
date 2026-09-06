#!/usr/bin/env python3
"""Score candidates with the isolated SAFC-EquiScore-TL head ensemble."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    adapter_source_sha256,
    atomic_json,
    load_config,
    record_path,
    repo_path,
    require_columns,
    require_reference_device,
    require_reference_runtime,
    set_status,
    sha256_file,
)
from head_model import TransferHead, apply_minmax, safe_load_state_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--metadata-id-column", default="molecule_uid")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _resolve_record_path(value: object) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        raise ValueError("Model manifests must not contain absolute paths")
    resolved = (REPO_ROOT / path).resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError("Model artifact path escapes the repository") from exc
    return resolved


def _model_artifact_paths(model_manifest: pd.DataFrame) -> list[tuple[Path, Path]]:
    paths = [
        (_resolve_record_path(row.checkpoint), _resolve_record_path(row.scaler))
        for row in model_manifest.itertuples(index=False)
    ]
    checkpoints = [str(checkpoint) for checkpoint, _scaler in paths]
    scalers = [str(scaler) for _checkpoint, scaler in paths]
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("Transfer-head manifest reuses a checkpoint artifact path")
    if len(set(scalers)) != len(scalers):
        raise ValueError("Transfer-head manifest reuses a scaler artifact path")
    return paths


def _normalize_model_member_columns(model_manifest: pd.DataFrame) -> pd.DataFrame:
    normalized = model_manifest.copy()
    for column in ["repeat", "fold", "model_seed"]:
        numeric = pd.to_numeric(normalized[column], errors="raise").to_numpy(
            dtype=float
        )
        if (
            not np.isfinite(numeric).all()
            or not np.equal(numeric, np.floor(numeric)).all()
        ):
            raise ValueError(f"Transfer-head {column} values must be finite integers")
        normalized[column] = numeric.astype(int)
    return normalized


def _validate_complex_aggregate(
    ligand_ids: np.ndarray,
    embeddings: np.ndarray,
    complex_ids: np.ndarray,
    complex_ligand_ids: np.ndarray,
    complex_embeddings: np.ndarray,
    *,
    expected_dim: int,
    expected_count: int,
) -> None:
    if complex_ids.ndim != 1 or complex_ligand_ids.shape != (len(complex_ids),):
        raise ValueError("Candidate per-complex IDs must be aligned 1-D arrays")
    if complex_embeddings.shape != (len(complex_ids), expected_dim):
        raise ValueError("Candidate per-complex embedding matrix has the wrong shape")
    if len(set(complex_ids)) != len(complex_ids):
        raise ValueError("Candidate per-complex IDs are not unique")
    if not np.isfinite(complex_embeddings).all():
        raise ValueError("Candidate per-complex embeddings contain non-finite values")
    unique_complex_ligands, complex_counts = np.unique(
        complex_ligand_ids, return_counts=True
    )
    if set(unique_complex_ligands) != set(ligand_ids):
        raise ValueError(
            "Candidate aggregate and complex archive have different ligands"
        )
    if not np.all(complex_counts == expected_count):
        raise ValueError("Candidate per-complex archive lacks the complete ensemble")
    recomputed_means = np.vstack(
        [
            complex_embeddings[complex_ligand_ids == ligand_id].mean(axis=0)
            for ligand_id in ligand_ids
        ]
    ).astype(np.float32)
    if not np.allclose(recomputed_means, embeddings, rtol=1e-5, atol=1e-6):
        raise ValueError(
            "Candidate aggregate is not the mean of its per-complex embeddings"
        )


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    adapter_hash = adapter_source_sha256()
    require_reference_device(config, args.device)
    versions = require_reference_runtime(config)
    embedding_path = Path(args.embeddings).expanduser().resolve()
    with np.load(embedding_path, allow_pickle=False) as archive:
        if not {"ligand_ids", "embeddings", "conformation_counts"} <= set(
            archive.files
        ):
            raise ValueError("Candidate archive lacks required arrays")
        ligand_ids = archive["ligand_ids"].astype(str)
        embeddings = archive["embeddings"].astype(np.float32)
        counts = archive["conformation_counts"].astype(int)
    expected_dim = int(config["encoder"]["embedding_dimension"])
    expected_count = int(config["inputs"]["expected_receptors_per_ligand"])
    if ligand_ids.ndim != 1 or counts.shape != (len(ligand_ids),):
        raise ValueError("Candidate ligand IDs and counts must be aligned 1-D arrays")
    if embeddings.shape != (len(ligand_ids), expected_dim):
        raise ValueError("Candidate embedding matrix has the wrong shape")
    if len(set(ligand_ids)) != len(ligand_ids):
        raise ValueError("Candidate ligand IDs are not unique")
    if not np.all(counts == expected_count):
        raise ValueError("Candidate scoring requires the complete receptor ensemble")
    if not np.isfinite(embeddings).all():
        raise ValueError("Candidate embedding matrix contains non-finite values")

    embedding_provenance_path = embedding_path.with_suffix(".provenance.json")
    if not embedding_provenance_path.is_file():
        raise FileNotFoundError("Candidate embedding provenance is required")
    embedding_provenance = json.loads(
        embedding_provenance_path.read_text(encoding="utf-8")
    )
    embedding_profile = embedding_provenance.get("source_checkpoint_profile")
    embedding_checkpoint_hash = embedding_provenance.get("source_checkpoint_sha256")
    expected_embedding_provenance = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "config_sha256": sha256_file(config_path),
        "adapter_source_sha256": adapter_hash,
        "dataset_id": "candidates",
        "output_sha256": sha256_file(embedding_path),
        "expected_conformations": expected_count,
        "n_ligands": len(ligand_ids),
        "n_incomplete": 0,
        "n_source_failed": 0,
        "receptor_ensemble_sha256": sha256_file(
            repo_path(config["inputs"]["receptor_ensemble"])
        ),
        "runtime_versions": versions,
    }
    for key, expected_value in expected_embedding_provenance.items():
        if embedding_provenance.get(key) != expected_value:
            raise ValueError(
                f"Candidate embedding provenance mismatch for {key}: "
                f"expected {expected_value!r}, found {embedding_provenance.get(key)!r}"
            )
    checkpoint_entry = config["upstream"]["checkpoints"].get(embedding_profile)
    if (
        checkpoint_entry is None
        or checkpoint_entry["sha256"] != embedding_checkpoint_hash
    ):
        raise ValueError("Candidate embeddings use an unknown upstream checkpoint")
    canonical_embedding_path = (
        repo_path(config["runtime"]["data_dir"])
        / "embeddings"
        / "candidates"
        / str(embedding_profile)
        / "ligand_embeddings.npz"
    )
    if embedding_path != canonical_embedding_path:
        raise ValueError(
            f"Canonical prediction requires embedding archive {canonical_embedding_path}"
        )

    complex_source = embedding_provenance.get("source")
    if (
        not isinstance(complex_source, str)
        or complex_source.startswith("external:")
        or Path(complex_source).is_absolute()
    ):
        raise ValueError(
            "Candidate aggregate must identify its repository-relative complex archive"
        )
    complex_path = _resolve_record_path(complex_source)
    if not complex_path.is_file() or embedding_provenance.get(
        "source_sha256"
    ) != sha256_file(complex_path):
        raise ValueError("Candidate per-complex archive is missing or has changed")
    complex_provenance_path = complex_path.with_suffix(".provenance.json")
    if not complex_provenance_path.is_file() or embedding_provenance.get(
        "source_provenance_sha256"
    ) != sha256_file(complex_provenance_path):
        raise ValueError("Candidate per-complex provenance is missing or has changed")
    complex_provenance = json.loads(complex_provenance_path.read_text(encoding="utf-8"))
    expected_complex_provenance = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "adapter_source_sha256": adapter_hash,
        "config_sha256": sha256_file(config_path),
        "dataset_id": "candidates",
        "output": record_path(complex_path),
        "output_sha256": sha256_file(complex_path),
        "n_failed": 0,
        "checkpoint_profile": embedding_profile,
        "checkpoint_sha256": embedding_checkpoint_hash,
        "runtime_versions": versions,
    }
    for key, expected_value in expected_complex_provenance.items():
        if complex_provenance.get(key) != expected_value:
            raise ValueError(f"Candidate per-complex provenance mismatch for {key}")
    with np.load(complex_path, allow_pickle=False) as archive:
        if not {"complex_ids", "ligand_ids", "embeddings"} <= set(archive.files):
            raise ValueError("Candidate per-complex archive lacks required arrays")
        complex_ids = archive["complex_ids"].astype(str)
        complex_ligand_ids = archive["ligand_ids"].astype(str)
        complex_embeddings = archive["embeddings"].astype(np.float32)
    _validate_complex_aggregate(
        ligand_ids,
        embeddings,
        complex_ids,
        complex_ligand_ids,
        complex_embeddings,
        expected_dim=expected_dim,
        expected_count=expected_count,
    )

    model_dir = (
        repo_path(config["runtime"]["data_dir"])
        / "model_artifacts"
        / str(embedding_profile)
        / "transfer_head"
    )
    model_manifest_path = model_dir / "model_manifest.csv"
    model_manifest = pd.read_csv(model_manifest_path)
    require_columns(
        model_manifest.columns,
        {
            "checkpoint",
            "checkpoint_sha256",
            "repeat",
            "fold",
            "model_seed",
            "scaler",
            "scaler_sha256",
            "checkpoint_profile",
            "upstream_checkpoint_sha256",
            "config_sha256",
            "adapter_source_sha256",
        },
        model_manifest_path,
    )
    if model_manifest.empty:
        raise ValueError("Transfer-head model manifest is empty")
    model_manifest = _normalize_model_member_columns(model_manifest)
    if model_manifest.duplicated(["repeat", "fold"]).any():
        raise ValueError(
            "Transfer-head model manifest has duplicate repeat/fold members"
        )
    artifact_paths = _model_artifact_paths(model_manifest)
    cv_summary_path = model_dir / "cv_summary.json"
    if not cv_summary_path.is_file():
        raise FileNotFoundError("Transfer-head cv_summary.json is required")
    cv_summary = json.loads(cv_summary_path.read_text(encoding="utf-8"))
    expected_cv_values = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "status": "cv_recomputed",
        "config_sha256": sha256_file(config_path),
        "adapter_source_sha256": adapter_hash,
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "n_models": len(model_manifest),
        "checkpoint_profile": embedding_profile,
        "upstream_checkpoint_sha256": embedding_checkpoint_hash,
        "architecture": list(config["transfer_head"]["architecture"]),
        "folds": int(config["transfer_head"]["folds"]),
        "repeats": int(config["transfer_head"]["repeats"]),
        "epochs": int(config["transfer_head"]["epochs"]),
        "batch_size": int(config["transfer_head"]["batch_size"]),
        "learning_rate": float(config["transfer_head"]["learning_rate"]),
        "loss": config["transfer_head"]["loss"],
        "optimizer": config["transfer_head"]["optimizer"],
        "split": config["transfer_head"]["split"],
        "scaler_id": config["transfer_head"]["scaler"],
        "base_seed": int(config["transfer_head"]["seed"]),
        "device": config["runtime"]["device"],
        "label_source": config["inputs"]["label_source"],
        "label_column": config["inputs"]["label_column"],
        "label_threshold": config["inputs"]["label_threshold"],
        "labels": record_path(repo_path(config["inputs"]["labels"])),
        "labels_sha256": sha256_file(repo_path(config["inputs"]["labels"])),
        "runtime_versions": versions,
    }
    for key, expected_value in expected_cv_values.items():
        if cv_summary.get(key) != expected_value:
            raise ValueError(f"CV provenance mismatch for {key}")
    folds = int(cv_summary.get("folds", 0))
    repeats = int(cv_summary.get("repeats", 0))
    expected_members = {
        (repeat, fold) for repeat in range(repeats) for fold in range(folds)
    }
    observed_members = {
        (int(repeat), int(fold))
        for repeat, fold in zip(model_manifest["repeat"], model_manifest["fold"])
    }
    if observed_members != expected_members or len(model_manifest) != folds * repeats:
        raise ValueError("Transfer-head model manifest is incomplete")
    expected_model_seeds = (
        int(config["transfer_head"]["seed"])
        + model_manifest["repeat"] * 1000
        + model_manifest["fold"]
    )
    if not np.array_equal(model_manifest["model_seed"], expected_model_seeds):
        raise ValueError(
            "Transfer-head model seeds do not follow the canonical formula"
        )
    if set(model_manifest["config_sha256"].astype(str)) != {sha256_file(config_path)}:
        raise ValueError(
            "Transfer-head models were produced with a different configuration"
        )
    if set(model_manifest["adapter_source_sha256"].astype(str)) != {adapter_hash}:
        raise ValueError(
            "Transfer-head models were produced with different adapter code"
        )
    if not embedding_profile or not embedding_checkpoint_hash:
        raise ValueError("Candidate embeddings lack upstream checkpoint provenance")
    if set(model_manifest["checkpoint_profile"].astype(str)) != {embedding_profile}:
        raise ValueError("Training and candidate embeddings use different checkpoints")
    if set(model_manifest["upstream_checkpoint_sha256"].astype(str)) != {
        embedding_checkpoint_hash
    }:
        raise ValueError("Training and candidate upstream checkpoint hashes differ")

    member_scores = []
    for row, (checkpoint_path, scaler_path) in zip(
        model_manifest.itertuples(index=False), artifact_paths
    ):
        if sha256_file(checkpoint_path) != str(row.checkpoint_sha256):
            raise RuntimeError(
                f"Transfer-head checkpoint hash mismatch: {checkpoint_path}"
            )
        if sha256_file(scaler_path) != str(row.scaler_sha256):
            raise RuntimeError(f"Scaler hash mismatch: {scaler_path}")
        with np.load(scaler_path, allow_pickle=False) as scaler:
            minimum = scaler["minimum"].astype(np.float32)
            scale = scaler["scale"].astype(np.float32)
        if minimum.shape != (expected_dim,) or scale.shape != (expected_dim,):
            raise ValueError(f"Scaler dimension mismatch: {scaler_path}")
        if (
            not np.isfinite(minimum).all()
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise ValueError(f"Scaler contains invalid values: {scaler_path}")
        values = apply_minmax(embeddings, minimum, scale)
        if not np.isfinite(values).all():
            raise ValueError("Scaled candidate embeddings contain non-finite values")
        model = TransferHead(expected_dim).to(args.device)
        model.load_state_dict(
            safe_load_state_dict(str(checkpoint_path), args.device), strict=True
        )
        model.eval()
        with torch.inference_mode():
            probabilities = (
                torch.sigmoid(model(torch.from_numpy(values).to(args.device)))
                .cpu()
                .numpy()
            )
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Transfer head produced non-finite candidate scores")
        member_scores.append(probabilities.astype(np.float32))
    score_matrix = np.vstack(member_scores)
    score_mean = score_matrix.mean(axis=0)
    score_std = score_matrix.std(axis=0)

    metadata_path = repo_path(config["inputs"]["candidate_metadata"])
    metadata = pd.read_csv(metadata_path)
    require_columns(
        metadata.columns,
        {args.metadata_id_column, "canonical_smiles", "inchi_key"},
        metadata_path,
    )
    if (
        metadata[[args.metadata_id_column, "canonical_smiles", "inchi_key"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Candidate metadata contains missing molecular identity")
    metadata_ids = metadata[args.metadata_id_column].astype(str)
    if metadata_ids.duplicated().any():
        raise ValueError("Candidate metadata IDs are not unique")
    source_manifest_path = _resolve_record_path(
        embedding_provenance.get("source_complex_manifest")
    )
    if not source_manifest_path.is_file() or embedding_provenance.get(
        "source_complex_manifest_sha256"
    ) != sha256_file(source_manifest_path):
        raise ValueError("Candidate complex manifest is missing or has changed")
    source_manifest = pd.read_csv(source_manifest_path)
    require_columns(
        source_manifest.columns,
        {"ligand_id", "canonical_smiles", "inchi_key"},
        source_manifest_path,
    )
    identity_columns = ["canonical_smiles", "inchi_key"]
    if source_manifest[["ligand_id", *identity_columns]].isna().any().any():
        raise ValueError("Candidate complex manifest has missing molecular identity")
    if (
        source_manifest.groupby("ligand_id")[identity_columns]
        .nunique(dropna=False)
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Candidate complex manifest has inconsistent ligand identity")
    source_identity = source_manifest.drop_duplicates("ligand_id").set_index(
        source_manifest.drop_duplicates("ligand_id")["ligand_id"].astype(str)
    )
    metadata_identity = metadata.set_index(metadata_ids)
    if set(source_identity.index) != set(metadata_identity.index) or set(
        source_identity.index
    ) != set(ligand_ids):
        raise ValueError(
            "Candidate metadata, graphs, and embeddings have different IDs"
        )
    source_identity = source_identity.loc[metadata_identity.index]
    for column in identity_columns:
        if not np.array_equal(
            source_identity[column].astype(str).to_numpy(),
            metadata_identity[column].astype(str).to_numpy(),
        ):
            raise ValueError(
                f"Candidate {column} differs from the identity used to build graphs"
            )
    lookup = pd.DataFrame(
        {
            args.metadata_id_column: ligand_ids,
            config["backend"]["score_column"]: score_mean,
            f"{config['backend']['score_column']}_std": score_std,
            f"{config['backend']['score_column']}_n_models": score_matrix.shape[0],
            f"{config['backend']['score_column']}_n_conformations": counts,
        }
    )
    output_frame = metadata.merge(
        lookup,
        on=args.metadata_id_column,
        how="left",
        validate="one_to_one",
    )
    score_column = config["backend"]["score_column"]
    if output_frame[score_column].isna().any() or len(output_frame) != len(ligand_ids):
        raise ValueError("Candidate metadata and embedding IDs are not identical")
    output_frame["safc_equiscore_tl_global_rank"] = (
        output_frame[score_column].rank(method="first", ascending=False).astype(int)
    )
    if "tool" in output_frame:
        output_frame["safc_equiscore_tl_tool_rank"] = (
            output_frame.groupby("tool", sort=False)[score_column]
            .rank(method="first", ascending=False)
            .astype(int)
        )
    threshold = float(config["transfer_head"]["decision_threshold"])
    output_frame["safc_equiscore_tl_predicted_active"] = (
        output_frame[score_column] >= threshold
    )
    output_path = (
        repo_path(config["runtime"]["result_dir"])
        / f"all_12_workflows_braf_3skc_safc_equiscore_tl_{embedding_profile}.csv"
    )
    try:
        output_relative = output_path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError(
            "Candidate score output must remain inside the repository"
        ) from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_path = (
        repo_path(config["runtime"]["result_dir"])
        / "status"
        / f"{embedding_profile}.json"
    )
    set_status(
        status_path,
        "cv_recomputed",
        {**cv_summary, "prediction_in_progress": True},
        invalidate_downstream=True,
    )
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary_output = Path(handle.name)
        output_frame.sort_values("safc_equiscore_tl_global_rank").to_csv(
            handle, index=False
        )
    temporary_output.replace(output_path)
    summary = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "status": "candidate_scoring_recomputed",
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "adapter_source_sha256": adapter_hash,
        "checkpoint_profile": embedding_profile,
        "upstream_checkpoint_sha256": embedding_checkpoint_hash,
        "score_column": score_column,
        "embedding_archive": record_path(embedding_path),
        "embedding_sha256": sha256_file(embedding_path),
        "embedding_provenance_sha256": sha256_file(embedding_provenance_path),
        "model_manifest": record_path(model_manifest_path),
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "cv_summary": record_path(cv_summary_path),
        "cv_summary_sha256": sha256_file(cv_summary_path),
        "candidate_metadata": record_path(metadata_path),
        "candidate_metadata_sha256": sha256_file(metadata_path),
        "n_candidates": len(output_frame),
        "n_models": int(score_matrix.shape[0]),
        "expected_conformations": expected_count,
        "decision_threshold": threshold,
        "output": str(output_relative),
        "output_sha256": sha256_file(output_path),
        "paper_result": False,
        "runtime_versions": versions,
    }
    atomic_json(output_path.with_suffix(".provenance.json"), summary)
    set_status(
        status_path,
        "candidate_scoring_recomputed",
        summary,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
