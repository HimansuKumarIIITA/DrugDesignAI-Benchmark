#!/usr/bin/env python3
"""Train repeated scaffold-CV BRAF heads on true EquiScore embeddings."""

from __future__ import annotations

import argparse
import atexit
import json
import shutil
import tempfile
import uuid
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
from head_model import TransferHead, apply_minmax, fit_fold_minmax, seed_everything
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _scaffold(smiles: str, ligand_id: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit cannot parse training SMILES for {ligand_id}")
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)
    return scaffold or f"__acyclic__:{ligand_id}"


def scaffold_folds(
    ligand_ids: np.ndarray,
    smiles: np.ndarray,
    labels: np.ndarray,
    n_folds: int,
    seed: int,
) -> list[np.ndarray]:
    groups: dict[str, list[int]] = {}
    for index, (ligand_id, value) in enumerate(zip(ligand_ids, smiles)):
        groups.setdefault(_scaffold(str(value), str(ligand_id)), []).append(index)
    if len(groups) < n_folds:
        raise ValueError(f"Only {len(groups)} scaffold groups for {n_folds} folds")

    rng = np.random.default_rng(seed)
    items = list(groups.items())
    rng.shuffle(items)
    items.sort(key=lambda item: len(item[1]), reverse=True)
    fold_rows: list[list[int]] = [[] for _ in range(n_folds)]
    fold_total = np.zeros(n_folds, dtype=float)
    fold_positive = np.zeros(n_folds, dtype=float)
    fold_negative = np.zeros(n_folds, dtype=float)
    target_total = len(labels) / n_folds
    target_positive = float(labels.sum()) / n_folds
    target_negative = float((labels == 0).sum()) / n_folds
    for _name, indices in items:
        count = len(indices)
        positives = float(labels[indices].sum())
        negatives = count - positives
        costs = (
            np.square((fold_total + count) / max(target_total, 1.0))
            + np.square((fold_positive + positives) / max(target_positive, 1.0))
            + np.square((fold_negative + negatives) / max(target_negative, 1.0))
        )
        destination = int(np.argmin(costs))
        fold_rows[destination].extend(indices)
        fold_total[destination] += count
        fold_positive[destination] += positives
        fold_negative[destination] += negatives
    folds = [np.asarray(sorted(rows), dtype=int) for rows in fold_rows]
    concatenated = np.concatenate(folds)
    if len(concatenated) != len(labels) or len(set(concatenated.tolist())) != len(
        labels
    ):
        raise RuntimeError("Scaffold fold assignment is not a partition")
    return folds


def _metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    negative = labels == 0
    specificity = float((predictions[negative] == 0).mean())
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "specificity": specificity,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def _portable(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError as exc:
        raise ValueError(f"Output must remain inside the repository: {path}") from exc


def _publish_staged_directory(staging: Path, destination: Path) -> None:
    """Publish one complete artifact set, restoring the old set on failure."""
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Model destination is not a directory: {destination}")
    backup = destination.with_name(f".{destination.name}.backup.{uuid.uuid4().hex}")
    had_previous = destination.exists()
    if had_previous:
        destination.replace(backup)
    try:
        staging.replace(destination)
    except Exception:
        if had_previous and backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    if had_previous:
        shutil.rmtree(backup)


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    adapter_hash = adapter_source_sha256()
    require_reference_device(config, args.device)
    versions = require_reference_runtime(config)
    if config["inputs"]["label_source"] != "retained_binary_label":
        raise ValueError("EquiScore-TL only accepts label_source=retained_binary_label")
    if config["inputs"]["label_threshold"] is not None:
        raise ValueError("EquiScore-TL forbids a pActivity-derived label threshold")

    head_config = config["transfer_head"]
    n_folds = int(head_config["folds"])
    repeats = int(head_config["repeats"])
    epochs = int(head_config["epochs"])
    batch_size = int(head_config["batch_size"])
    base_seed = int(head_config["seed"])
    if n_folds < 2 or min(repeats, epochs, batch_size) < 1:
        raise ValueError(
            "folds must be >=2; repeats, epochs, and batch size must be positive"
        )

    embedding_path = Path(args.embeddings).expanduser().resolve()
    with np.load(embedding_path, allow_pickle=False) as archive:
        if not {"ligand_ids", "embeddings", "conformation_counts"} <= set(
            archive.files
        ):
            raise ValueError(
                "Aggregated archive lacks ligand_ids/embeddings/conformation_counts"
            )
        ligand_ids = archive["ligand_ids"].astype(str)
        embeddings = archive["embeddings"].astype(np.float32)
        counts = archive["conformation_counts"].astype(int)
    expected_dim = int(config["encoder"]["embedding_dimension"])
    expected_conformations = int(config["inputs"]["expected_receptors_per_ligand"])
    if ligand_ids.ndim != 1 or counts.shape != (len(ligand_ids),):
        raise ValueError("Aggregated ligand IDs and counts must be aligned 1-D arrays")
    if embeddings.shape != (len(ligand_ids), expected_dim):
        raise ValueError(
            f"Expected {(len(ligand_ids), expected_dim)}, found {embeddings.shape}"
        )
    if len(set(ligand_ids)) != len(ligand_ids):
        raise ValueError("Aggregated ligand IDs are not unique")
    if not np.all(counts == expected_conformations):
        raise ValueError("Training requires complete receptor-ensemble coverage")
    if not np.isfinite(embeddings).all():
        raise ValueError("Aggregated embeddings contain non-finite values")

    labels_path = repo_path(config["inputs"]["labels"])
    labels_frame = pd.read_csv(labels_path)
    id_column = config["inputs"]["label_id_column"]
    label_column = config["inputs"]["label_column"]
    require_columns(
        labels_frame.columns,
        {id_column, label_column, "smiles_canon"},
        labels_path,
    )
    if labels_frame[[id_column, label_column, "smiles_canon"]].isna().any().any():
        raise ValueError("Label table contains missing IDs, labels, or SMILES")
    if labels_frame[id_column].astype(str).duplicated().any():
        raise ValueError("Label IDs are not unique")
    labels_frame[label_column] = pd.to_numeric(
        labels_frame[label_column], errors="raise"
    )
    if set(labels_frame[label_column].unique()) != {0, 1}:
        raise ValueError("Retained label column must contain both and only 0 and 1")
    indexed = labels_frame.set_index(labels_frame[id_column].astype(str), drop=False)
    missing = sorted(set(ligand_ids) - set(indexed.index))
    extra = sorted(set(indexed.index) - set(ligand_ids))
    if missing or extra:
        raise ValueError(
            f"Embedding/label ID mismatch: missing_labels={missing[:5]}, "
            f"missing_embeddings={extra[:5]}"
        )
    ordered = indexed.loc[ligand_ids]
    labels = ordered[label_column].to_numpy(dtype=np.int64)
    smiles = ordered["smiles_canon"].astype(str).to_numpy()

    aggregate_provenance_path = embedding_path.with_suffix(".provenance.json")
    aggregate_provenance = (
        json.loads(aggregate_provenance_path.read_text(encoding="utf-8"))
        if aggregate_provenance_path.is_file()
        else {}
    )
    config_hash = sha256_file(config_path)
    if aggregate_provenance.get("backend_id") != config["backend"]["id"]:
        raise ValueError("Aggregated embeddings have the wrong backend provenance")
    if aggregate_provenance.get("config_sha256") != config_hash:
        raise ValueError(
            "Aggregated embeddings were produced with a different configuration"
        )
    if aggregate_provenance.get("adapter_source_sha256") != adapter_hash:
        raise ValueError(
            "Aggregated embeddings were produced with different adapter code"
        )
    if aggregate_provenance.get("output_sha256") != sha256_file(embedding_path):
        raise ValueError("Aggregated embedding provenance does not match its archive")
    if aggregate_provenance.get("n_incomplete") != 0:
        raise ValueError("Training requires an aggregate with no incomplete ensembles")
    if aggregate_provenance.get("n_source_failed") != 0:
        raise ValueError("Training requires per-complex extraction with no failures")
    if aggregate_provenance.get("dataset_id") != "training":
        raise ValueError("Training requires a training embedding artifact")
    if aggregate_provenance.get("runtime_versions") != versions:
        raise ValueError("Training embeddings were built under a different runtime")
    if aggregate_provenance.get("expected_conformations") != expected_conformations:
        raise ValueError("Aggregated embedding provenance has the wrong ensemble size")
    if aggregate_provenance.get("receptor_ensemble_sha256") != sha256_file(
        repo_path(config["inputs"]["receptor_ensemble"])
    ):
        raise ValueError("Aggregated embeddings use a different receptor ensemble")
    checkpoint_profile = aggregate_provenance.get("source_checkpoint_profile")
    checkpoint_hash = aggregate_provenance.get("source_checkpoint_sha256")
    if not checkpoint_profile or not checkpoint_hash:
        raise ValueError("Aggregated embeddings lack upstream checkpoint provenance")
    canonical_embedding_path = (
        repo_path(config["runtime"]["data_dir"])
        / "embeddings"
        / "training"
        / str(checkpoint_profile)
        / "ligand_embeddings.npz"
    )
    if embedding_path != canonical_embedding_path:
        raise ValueError(
            f"Canonical training requires embedding archive {canonical_embedding_path}"
        )

    complex_source = aggregate_provenance.get("source")
    if (
        not isinstance(complex_source, str)
        or complex_source.startswith("external:")
        or Path(complex_source).is_absolute()
    ):
        raise ValueError(
            "Aggregated provenance must identify its repository-relative complex archive"
        )
    complex_path = repo_path(complex_source)
    if not complex_path.is_file():
        raise FileNotFoundError(
            f"Per-complex embedding archive is missing: {complex_path}"
        )
    if aggregate_provenance.get("source_sha256") != sha256_file(complex_path):
        raise ValueError("Per-complex embedding archive hash does not match provenance")
    complex_provenance_path = complex_path.with_suffix(".provenance.json")
    if not complex_provenance_path.is_file():
        raise FileNotFoundError("Per-complex embedding provenance is missing")
    if aggregate_provenance.get("source_provenance_sha256") != sha256_file(
        complex_provenance_path
    ):
        raise ValueError("Per-complex provenance hash does not match the aggregate")
    complex_provenance = json.loads(complex_provenance_path.read_text(encoding="utf-8"))
    if complex_provenance.get("dataset_id") != "training":
        raise ValueError("Per-complex archive is not a training artifact")
    if complex_provenance.get("adapter_source_sha256") != adapter_hash:
        raise ValueError("Per-complex embeddings used different adapter code")
    if complex_provenance.get("checkpoint_profile") != checkpoint_profile or (
        complex_provenance.get("checkpoint_sha256") != checkpoint_hash
    ):
        raise ValueError("Per-complex and aggregate checkpoint provenance differs")
    with np.load(complex_path, allow_pickle=False) as archive:
        if not {"complex_ids", "ligand_ids", "embeddings"} <= set(archive.files):
            raise ValueError("Per-complex archive lacks required arrays")
        complex_ids = archive["complex_ids"].astype(str)
        complex_ligand_ids = archive["ligand_ids"].astype(str)
        complex_embeddings = archive["embeddings"].astype(np.float32)
    if complex_ids.ndim != 1 or complex_ligand_ids.shape != (len(complex_ids),):
        raise ValueError("Per-complex IDs must be aligned one-dimensional arrays")
    if complex_embeddings.shape != (len(complex_ids), expected_dim):
        raise ValueError("Per-complex embedding matrix has the wrong shape")
    if len(complex_ligand_ids) != len(complex_ids):
        raise ValueError("Per-complex ligand IDs do not align with complex IDs")
    if len(set(complex_ids)) != len(complex_ids):
        raise ValueError("Per-complex IDs are not unique")
    if not np.isfinite(complex_embeddings).all():
        raise ValueError("Per-complex embeddings contain non-finite values")
    unique_complex_ligands, complex_counts = np.unique(
        complex_ligand_ids, return_counts=True
    )
    if set(unique_complex_ligands) != set(ligand_ids):
        raise ValueError("Aggregated and per-complex ligand IDs are not identical")
    if not np.all(complex_counts == expected_conformations):
        raise ValueError("Per-complex archive does not contain the complete ensemble")
    recomputed_means = np.vstack(
        [
            complex_embeddings[complex_ligand_ids == ligand_id].mean(axis=0)
            for ligand_id in ligand_ids
        ]
    ).astype(np.float32)
    if not np.allclose(recomputed_means, embeddings, rtol=1e-5, atol=1e-6):
        raise ValueError(
            "Aggregated embeddings are not the means of their complex archive"
        )

    source_manifest_value = aggregate_provenance.get("source_complex_manifest")
    if (
        not isinstance(source_manifest_value, str)
        or Path(source_manifest_value).is_absolute()
    ):
        raise ValueError("Training complex-manifest path must be repository-relative")
    source_manifest_path = repo_path(source_manifest_value)
    try:
        source_manifest_path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError(
            "Training complex-manifest path escapes the repository"
        ) from exc
    if not source_manifest_path.is_file() or aggregate_provenance.get(
        "source_complex_manifest_sha256"
    ) != sha256_file(source_manifest_path):
        raise ValueError("Training complex manifest is missing or has changed")
    source_manifest = pd.read_csv(source_manifest_path)
    require_columns(
        source_manifest.columns,
        {"ligand_id", "canonical_smiles", "inchi_key", "label"},
        source_manifest_path,
    )
    identity_columns = ["canonical_smiles", "inchi_key", "label"]
    if source_manifest[["ligand_id", *identity_columns]].isna().any().any():
        raise ValueError("Training complex manifest has missing molecular identity")
    if (
        source_manifest.groupby("ligand_id")[identity_columns]
        .nunique(dropna=False)
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Training complex manifest has inconsistent ligand identity")
    source_identity = source_manifest.drop_duplicates("ligand_id").set_index(
        source_manifest.drop_duplicates("ligand_id")["ligand_id"].astype(str)
    )
    if set(source_identity.index) != set(ligand_ids):
        raise ValueError(
            "Training complex manifest and embeddings have different ligands"
        )
    source_identity = source_identity.loc[ligand_ids]
    if not np.array_equal(
        source_identity["canonical_smiles"].astype(str).to_numpy(), smiles
    ):
        raise ValueError(
            "Training SMILES differ from those used to build EquiScore graphs"
        )
    if not np.array_equal(
        pd.to_numeric(source_identity["label"], errors="raise").to_numpy(dtype=int),
        labels,
    ):
        raise ValueError("Training labels differ from the graph-source manifest")
    if not np.array_equal(
        source_identity["inchi_key"].astype(str).to_numpy(), ligand_ids
    ):
        raise ValueError("Training InChIKeys differ from graph-source ligand IDs")
    output_dir = (
        repo_path(config["runtime"]["data_dir"])
        / "model_artifacts"
        / str(checkpoint_profile)
        / "transfer_head"
    )
    _portable(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    status_path = (
        repo_path(config["runtime"]["result_dir"])
        / "status"
        / f"{checkpoint_profile}.json"
    )
    set_status(
        status_path,
        "implementation_only",
        {
            "backend_id": config["backend"]["id"],
            "config_sha256": config_hash,
            "adapter_source_sha256": adapter_hash,
            "checkpoint_profile": checkpoint_profile,
            "upstream_checkpoint_sha256": checkpoint_hash,
            "training_in_progress": True,
        },
        invalidate_downstream=True,
    )
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging.", dir=output_dir.parent)
    )

    def cleanup_staging() -> None:
        shutil.rmtree(staging_dir, ignore_errors=True)

    atexit.register(cleanup_staging)
    checkpoint_dir = staging_dir / "checkpoints"
    scaler_dir = staging_dir / "scalers"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    scaler_dir.mkdir(parents=True, exist_ok=True)

    oof_sum = np.zeros(len(labels), dtype=np.float64)
    oof_count = np.zeros(len(labels), dtype=np.int32)
    fold_records: list[dict] = []
    model_records: list[dict] = []
    assignment_records: list[dict] = []
    threshold = float(head_config["decision_threshold"])

    for repeat in range(repeats):
        split_seed = base_seed + repeat
        fold_indices = scaffold_folds(
            ligand_ids, smiles, labels, n_folds=n_folds, seed=split_seed
        )
        for fold, validation_indices in enumerate(fold_indices):
            training_indices = np.concatenate(
                [values for number, values in enumerate(fold_indices) if number != fold]
            )
            if (
                len(np.unique(labels[training_indices])) != 2
                or len(np.unique(labels[validation_indices])) != 2
            ):
                raise RuntimeError(
                    f"repeat={repeat} fold={fold} does not contain both classes"
                )
            train_scaffolds = {
                _scaffold(smiles[index], ligand_ids[index])
                for index in training_indices
            }
            validation_scaffolds = {
                _scaffold(smiles[index], ligand_ids[index])
                for index in validation_indices
            }
            if train_scaffolds & validation_scaffolds:
                raise RuntimeError("Scaffold leakage detected")

            model_seed = base_seed + repeat * 1000 + fold
            seed_everything(model_seed)
            training_ligand_ids = ligand_ids[training_indices]
            minimum, scale, complex_training_mask = fit_fold_minmax(
                complex_embeddings,
                complex_ligand_ids,
                training_ligand_ids,
            )
            train_values = apply_minmax(embeddings[training_indices], minimum, scale)
            validation_values = apply_minmax(
                embeddings[validation_indices], minimum, scale
            )
            generator = torch.Generator().manual_seed(model_seed)
            loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(train_values),
                    torch.from_numpy(labels[training_indices].astype(np.float32)),
                ),
                batch_size=batch_size,
                shuffle=True,
                generator=generator,
            )
            model = TransferHead(expected_dim).to(args.device)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=float(head_config["learning_rate"])
            )
            criterion = nn.BCEWithLogitsLoss()
            model.train()
            final_loss = float("nan")
            for _epoch in range(epochs):
                losses = []
                for features, target in loader:
                    features = features.to(args.device)
                    target = target.to(args.device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(features), target)
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            "Transfer-head training produced non-finite loss"
                        )
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach().cpu()))
                final_loss = float(np.mean(losses))

            model.eval()
            with torch.inference_mode():
                validation_probability = (
                    torch.sigmoid(
                        model(torch.from_numpy(validation_values).to(args.device))
                    )
                    .cpu()
                    .numpy()
                )
            oof_sum[validation_indices] += validation_probability
            if not np.isfinite(validation_probability).all():
                raise RuntimeError(
                    "Transfer-head validation produced non-finite scores"
                )
            oof_count[validation_indices] += 1
            metrics = _metrics(
                labels[validation_indices], validation_probability, threshold
            )
            checkpoint_path = checkpoint_dir / f"repeat_{repeat:02d}_fold_{fold:02d}.pt"
            scaler_path = scaler_dir / f"repeat_{repeat:02d}_fold_{fold:02d}.npz"
            torch.save(
                {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                checkpoint_path,
            )
            np.savez_compressed(scaler_path, minimum=minimum, scale=scale)
            record = {
                "repeat": repeat,
                "fold": fold,
                "split_seed": split_seed,
                "model_seed": model_seed,
                "n_train": len(training_indices),
                "n_train_complexes": int(complex_training_mask.sum()),
                "n_validation": len(validation_indices),
                "n_train_positive": int(labels[training_indices].sum()),
                "n_validation_positive": int(labels[validation_indices].sum()),
                "final_training_loss": final_loss,
                **metrics,
            }
            fold_records.append(record)
            model_records.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "model_seed": model_seed,
                    "checkpoint": _portable(
                        output_dir / "checkpoints" / checkpoint_path.name
                    ),
                    "checkpoint_sha256": sha256_file(checkpoint_path),
                    "scaler": _portable(output_dir / "scalers" / scaler_path.name),
                    "scaler_sha256": sha256_file(scaler_path),
                    "checkpoint_profile": checkpoint_profile,
                    "upstream_checkpoint_sha256": checkpoint_hash,
                    "config_sha256": config_hash,
                    "adapter_source_sha256": adapter_hash,
                }
            )
            assignment_records.extend(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "ligand_id": ligand_ids[index],
                    "scaffold": _scaffold(smiles[index], ligand_ids[index]),
                    "label": int(labels[index]),
                }
                for index in validation_indices
            )
            print(
                f"repeat={repeat} fold={fold} seed={model_seed} "
                f"roc_auc={metrics['roc_auc']:.4f} pr_auc={metrics['pr_auc']:.4f}"
            )

    if not np.all(oof_count == repeats):
        raise RuntimeError(
            "Each ligand must receive exactly one OOF prediction per repeat"
        )
    oof_probability = (oof_sum / oof_count).astype(np.float32)
    global_metrics = _metrics(labels, oof_probability, threshold)
    pd.DataFrame(fold_records).to_csv(staging_dir / "fold_metrics.csv", index=False)
    staged_model_manifest_path = staging_dir / "model_manifest.csv"
    published_model_manifest_path = output_dir / "model_manifest.csv"
    pd.DataFrame(model_records).to_csv(staged_model_manifest_path, index=False)
    pd.DataFrame(assignment_records).to_csv(
        staging_dir / "fold_assignments.csv", index=False
    )
    pd.DataFrame(
        {
            "ligand_id": ligand_ids,
            "label": labels,
            "oof_probability": oof_probability,
            "oof_repeats": oof_count,
        }
    ).to_csv(staging_dir / "oof_predictions.csv", index=False)
    summary = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "status": "cv_recomputed",
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": config_hash,
        "adapter_source_sha256": adapter_hash,
        "embedding_archive": record_path(embedding_path),
        "embedding_sha256": sha256_file(embedding_path),
        "complex_embedding_archive": record_path(complex_path),
        "complex_embedding_sha256": sha256_file(complex_path),
        "model_manifest": record_path(published_model_manifest_path),
        "model_manifest_sha256": sha256_file(staged_model_manifest_path),
        "checkpoint_profile": checkpoint_profile,
        "upstream_checkpoint_sha256": checkpoint_hash,
        "label_source": "retained_binary_label",
        "labels": record_path(labels_path),
        "labels_sha256": sha256_file(labels_path),
        "label_column": label_column,
        "label_threshold": None,
        "architecture": [expected_dim, 64, 32, 1],
        "frozen_equiscore_backbone": True,
        "scaler": (
            "MinMax fitted over all complex embeddings belonging to training "
            "ligands in each fold, then applied before ligand-level mean scoring"
        ),
        "scaler_id": head_config["scaler"],
        "n_ligands": len(labels),
        "folds": n_folds,
        "repeats": repeats,
        "n_models": len(model_records),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": float(head_config["learning_rate"]),
        "device": args.device,
        "loss": head_config["loss"],
        "optimizer": head_config["optimizer"],
        "split": head_config["split"],
        "base_seed": base_seed,
        "model_seed_formula": "base_seed + repeat*1000 + fold",
        "runtime_versions": versions,
        "metrics": global_metrics,
    }
    atomic_json(staging_dir / "cv_summary.json", summary)
    _publish_staged_directory(staging_dir, output_dir)
    atexit.unregister(cleanup_staging)
    set_status(
        status_path,
        "cv_recomputed",
        summary,
        invalidate_downstream=True,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
