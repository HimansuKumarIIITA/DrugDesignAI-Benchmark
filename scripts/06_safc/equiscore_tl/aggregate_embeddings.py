#!/usr/bin/env python3
"""Aggregate true per-complex EquiScore embeddings over the receptor ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    adapter_source_sha256,
    atomic_json,
    load_config,
    record_path,
    repo_path,
    require_columns,
    require_reference_runtime,
    safe_identifier,
    sha256_file,
)

IDENTITY_COLUMNS = ["complex_id", "ligand_id", "receptor_id", "state_arm"]


def _validate_complex_identity_mapping(
    observed: pd.DataFrame,
    prepared: pd.DataFrame,
    *,
    require_exact: bool,
) -> None:
    require_columns(prepared.columns, {*IDENTITY_COLUMNS, "status"}, Path("prepared"))
    if prepared["complex_id"].astype(str).duplicated().any():
        raise ValueError("Prepared source manifest has duplicate complex IDs")
    ready = prepared.loc[
        prepared["status"].astype(str) == "ready", IDENTITY_COLUMNS
    ].copy()
    for column in IDENTITY_COLUMNS:
        ready[column] = ready[column].astype(str)
    source = ready.rename(
        columns={column: f"{column}_source" for column in IDENTITY_COLUMNS[1:]}
    )
    joined = observed.merge(
        source,
        on="complex_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (joined["_merge"] != "both").any():
        raise ValueError("Complex embedding IDs are absent from the prepared manifest")
    for column in IDENTITY_COLUMNS[1:]:
        if not np.array_equal(
            joined[column].astype(str).to_numpy(),
            joined[f"{column}_source"].astype(str).to_numpy(),
        ):
            raise ValueError(
                f"Complex embedding {column} mapping differs from preparation"
            )
    if require_exact and set(observed["complex_id"]) != set(ready["complex_id"]):
        raise ValueError(
            "Complete complex archive does not match every ready prepared row"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--dataset-id", required=True, choices=["training", "candidates"]
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--diagnostic-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    versions = require_reference_runtime(config)
    diagnostic_id = (
        safe_identifier(args.diagnostic_id, "diagnostic_id")
        if args.diagnostic_id
        else None
    )
    if args.allow_incomplete and diagnostic_id is None:
        raise ValueError("Incomplete aggregation requires --diagnostic-id")
    input_path = Path(args.input).expanduser().resolve()
    with np.load(input_path, allow_pickle=False) as archive:
        required = {
            "complex_ids",
            "ligand_ids",
            "receptor_ids",
            "state_arms",
            "embeddings",
            "ifp_interaction_counts",
            "ifp_unique_atom_pair_counts",
            "minimum_ligand_pocket_distances",
            "geometric_cross_edge_counts",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{input_path} is missing arrays: {sorted(missing)}")
        complex_ids = archive["complex_ids"].astype(str)
        ligand_ids = archive["ligand_ids"].astype(str)
        receptor_ids = archive["receptor_ids"].astype(str)
        state_arms = archive["state_arms"].astype(str)
        embeddings = archive["embeddings"].astype(np.float32)
        ifp_counts = archive["ifp_interaction_counts"].astype(int)
        ifp_unique_counts = archive["ifp_unique_atom_pair_counts"].astype(int)
        minimum_distances = archive["minimum_ligand_pocket_distances"].astype(float)
        cross_edge_counts = archive["geometric_cross_edge_counts"].astype(int)

    expected_dim = int(config["encoder"]["embedding_dimension"])
    for label, values in {
        "complex_ids": complex_ids,
        "ligand_ids": ligand_ids,
        "receptor_ids": receptor_ids,
        "state_arms": state_arms,
    }.items():
        if values.ndim != 1 or values.shape != (len(complex_ids),):
            raise ValueError(f"{label} must be a one-dimensional complex-aligned array")
    if embeddings.shape != (len(complex_ids), expected_dim):
        raise ValueError(
            f"Expected embeddings shape {(len(complex_ids), expected_dim)}, "
            f"found {embeddings.shape}"
        )
    if len(set(complex_ids)) != len(complex_ids):
        raise ValueError("complex_ids are not unique")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains non-finite values")
    if (
        ifp_counts.shape != (len(complex_ids),)
        or ifp_unique_counts.shape != (len(complex_ids),)
        or np.any(ifp_counts < 0)
        or np.any(ifp_unique_counts < 0)
        or np.any(ifp_unique_counts > ifp_counts)
    ):
        raise ValueError("Complex archive lacks valid nonnegative EquiScore IFP counts")
    if (
        minimum_distances.shape != (len(complex_ids),)
        or cross_edge_counts.shape != (len(complex_ids),)
        or not np.isfinite(minimum_distances).all()
        or np.any(minimum_distances < 0)
        or np.any(cross_edge_counts < 0)
    ):
        raise ValueError("Complex archive lacks valid geometric-contact QC values")

    source_provenance_path = input_path.with_suffix(".provenance.json")
    if not source_provenance_path.is_file():
        raise FileNotFoundError("Per-complex embedding provenance is required")
    source_provenance = json.loads(source_provenance_path.read_text(encoding="utf-8"))
    config_hash = sha256_file(config_path)
    adapter_hash = adapter_source_sha256()
    receptor_ensemble_hash = sha256_file(
        repo_path(config["inputs"]["receptor_ensemble"])
    )
    expected_values = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "config_sha256": config_hash,
        "adapter_source_sha256": adapter_hash,
        "dataset_id": args.dataset_id,
        "diagnostic_id": diagnostic_id,
        "upstream_revision": config["upstream"]["revision"],
        "representation": config["encoder"]["representation"],
        "embedding_dimension": expected_dim,
        "output": record_path(input_path),
        "output_sha256": sha256_file(input_path),
        "n_embedded": len(complex_ids),
        "receptor_ensemble_sha256": receptor_ensemble_hash,
    }
    for key, expected_value in expected_values.items():
        if source_provenance.get(key) != expected_value:
            raise ValueError(
                f"Per-complex provenance mismatch for {key}: "
                f"expected {expected_value!r}, found {source_provenance.get(key)!r}"
            )
    observed_ifp_summary = {
        "ifp_interaction_count_min": int(ifp_counts.min()),
        "ifp_interaction_count_max": int(ifp_counts.max()),
        "ifp_interaction_count_total": int(ifp_counts.sum()),
        "ifp_zero_interaction_complexes": int((ifp_counts == 0).sum()),
    }
    for key, expected_value in observed_ifp_summary.items():
        if source_provenance.get(key) != expected_value:
            raise ValueError(f"Per-complex IFP provenance mismatch for {key}")
    observed_geometry_summary = {
        "geometric_contact_cutoff_angstrom": float(
            config["encoder"]["geometric_cutoff_angstrom"]
        ),
        "minimum_ligand_pocket_distance_angstrom": float(minimum_distances.min()),
        "maximum_ligand_pocket_distance_angstrom": float(minimum_distances.max()),
        "geometric_cross_edge_count_min": int(cross_edge_counts.min()),
        "geometric_cross_edge_count_max": int(cross_edge_counts.max()),
        "geometric_cross_edge_count_total": int(cross_edge_counts.sum()),
        "zero_geometric_cross_edge_complexes": int((cross_edge_counts == 0).sum()),
    }
    for key, expected_value in observed_geometry_summary.items():
        if source_provenance.get(key) != expected_value:
            raise ValueError(f"Per-complex geometry provenance mismatch for {key}")
    if source_provenance.get("ifp_error_policy") != "fail":
        raise ValueError("Per-complex embeddings did not use fail-closed IFP errors")
    if source_provenance.get("zero_ifp_policy") != "allow_and_record":
        raise ValueError("Per-complex embeddings used an unsupported zero-IFP policy")
    if source_provenance.get("runtime_versions") != versions:
        raise ValueError("Per-complex embeddings were built under a different runtime")
    profile = source_provenance.get("checkpoint_profile")
    checkpoint = config["upstream"]["checkpoints"].get(profile)
    if (
        checkpoint is None
        or source_provenance.get("checkpoint_sha256") != checkpoint["sha256"]
    ):
        raise ValueError(
            "Per-complex provenance has an unknown or mismatched checkpoint"
        )
    runtime_root = repo_path(config["runtime"]["data_dir"])
    if diagnostic_id is not None:
        runtime_root = runtime_root / "diagnostics" / diagnostic_id
    canonical_input_path = (
        runtime_root
        / "embeddings"
        / args.dataset_id
        / str(profile)
        / "complex_embeddings.npz"
    )
    if input_path != canonical_input_path:
        raise ValueError(f"Canonical aggregation requires input {canonical_input_path}")
    output_path = input_path.with_name("ligand_embeddings.npz")
    n_failed = source_provenance.get("n_failed")
    n_source_requested = source_provenance.get("n_requested")
    if not isinstance(n_failed, int) or n_failed < 0:
        raise ValueError("Per-complex provenance has an invalid failure count")
    if n_source_requested != len(complex_ids) + n_failed:
        raise ValueError("Per-complex provenance row accounting is inconsistent")
    if n_failed and not args.allow_incomplete:
        raise RuntimeError(
            "Per-complex source contains failures; complete aggregation required"
        )
    complex_manifest_value = source_provenance.get("source_complex_manifest")
    if (
        not isinstance(complex_manifest_value, str)
        or Path(complex_manifest_value).is_absolute()
    ):
        raise ValueError("Source complex-manifest path must be repository-relative")
    complex_manifest_path = repo_path(complex_manifest_value)
    try:
        complex_manifest_path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError("Source complex-manifest path escapes the repository") from exc
    if not complex_manifest_path.is_file() or source_provenance.get(
        "source_complex_manifest_sha256"
    ) != sha256_file(complex_manifest_path):
        raise ValueError("Source complex manifest is missing or has changed")

    frame = pd.DataFrame(
        {
            "row": np.arange(len(complex_ids)),
            "complex_id": complex_ids,
            "ligand_id": ligand_ids,
            "receptor_id": receptor_ids,
            "state_arm": state_arms,
            "minimum_ligand_pocket_distance_angstrom": minimum_distances,
            "geometric_cross_edge_count": cross_edge_counts,
        }
    )
    prepared_manifest_value = source_provenance.get("source_manifest")
    if (
        not isinstance(prepared_manifest_value, str)
        or Path(prepared_manifest_value).is_absolute()
    ):
        raise ValueError(
            "Prepared-manifest provenance path must be repository-relative"
        )
    prepared_manifest_path = repo_path(prepared_manifest_value)
    try:
        prepared_manifest_path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError(
            "Prepared-manifest provenance path escapes repository"
        ) from exc
    if not prepared_manifest_path.is_file() or source_provenance.get(
        "source_manifest_sha256"
    ) != sha256_file(prepared_manifest_path):
        raise ValueError(
            "Prepared manifest is missing or differs from extraction provenance"
        )
    prepared_manifest = pd.read_csv(prepared_manifest_path)
    _validate_complex_identity_mapping(
        frame,
        prepared_manifest,
        require_exact=n_failed == 0,
    )
    if frame.duplicated(["ligand_id", "state_arm", "receptor_id"]).any():
        raise ValueError("Duplicate ligand/state/receptor embeddings found")
    expected = int(config["inputs"]["expected_receptors_per_ligand"])
    receptor_ensemble_path = repo_path(config["inputs"]["receptor_ensemble"])
    receptor_ensemble = pd.read_csv(receptor_ensemble_path)
    require_columns(
        receptor_ensemble.columns,
        {"state_arm", "receptor_id"},
        receptor_ensemble_path,
    )
    if (
        receptor_ensemble[["state_arm", "receptor_id"]].isna().any().any()
        or receptor_ensemble[["state_arm", "receptor_id"]]
        .astype(str)
        .apply(lambda column: column.str.strip().eq(""))
        .any()
        .any()
    ):
        raise ValueError("Selected receptor ensemble contains empty identifiers")
    expected_pairs = set(
        zip(
            receptor_ensemble["state_arm"].astype(str),
            receptor_ensemble["receptor_id"].astype(str),
        )
    )
    if len(expected_pairs) != expected:
        raise ValueError("Selected receptor ensemble does not match configured size")
    counts = frame.groupby("ligand_id", sort=False).size()
    incomplete = counts[counts != expected]
    if not incomplete.empty and not args.allow_incomplete:
        raise RuntimeError(
            f"{len(incomplete)} ligands lack exactly {expected} embeddings; "
            f"first examples: {incomplete.head().to_dict()}"
        )
    observed_by_ligand = {
        str(ligand_id): set(
            zip(group["state_arm"].astype(str), group["receptor_id"].astype(str))
        )
        for ligand_id, group in frame.groupby("ligand_id", sort=False)
    }
    wrong_ensembles = [
        ligand_id
        for ligand_id, observed in observed_by_ligand.items()
        if observed != expected_pairs
    ]
    if wrong_ensembles and not args.allow_incomplete:
        raise RuntimeError(
            "Complex embeddings do not use the exact selected receptor ensemble; "
            f"first examples: {wrong_ensembles[:5]}"
        )

    ordered_ligands = frame["ligand_id"].drop_duplicates().tolist()
    aggregated = np.vstack(
        [
            embeddings[
                frame.loc[frame["ligand_id"] == ligand_id, "row"].to_numpy()
            ].mean(axis=0)
            for ligand_id in ordered_ligands
        ]
    ).astype(np.float32)
    ligand_counts = counts.reindex(ordered_ligands).to_numpy(dtype=np.int32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        ligand_ids=np.asarray(ordered_ligands, dtype="U"),
        embeddings=aggregated,
        conformation_counts=ligand_counts,
    )
    coverage = pd.DataFrame(
        {"ligand_id": ordered_ligands, "conformation_count": ligand_counts}
    )
    coverage["minimum_ligand_pocket_distance_angstrom"] = np.asarray(
        [
            frame.loc[
                frame["ligand_id"] == ligand_id,
                "minimum_ligand_pocket_distance_angstrom",
            ].min()
            for ligand_id in ordered_ligands
        ],
        dtype=float,
    )
    coverage["zero_geometric_cross_edge_conformations"] = np.asarray(
        [
            (
                frame.loc[
                    frame["ligand_id"] == ligand_id,
                    "geometric_cross_edge_count",
                ]
                == 0
            ).sum()
            for ligand_id in ordered_ligands
        ],
        dtype=int,
    )
    for state in sorted(frame["state_arm"].unique()):
        per_state = (
            frame.loc[frame["state_arm"] == state]
            .groupby("ligand_id")
            .size()
            .reindex(ordered_ligands, fill_value=0)
        )
        coverage[f"n_{state}"] = per_state.to_numpy(dtype=int)
    coverage.to_csv(output_path.with_suffix(".coverage.csv"), index=False)

    metadata = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": config_hash,
        "adapter_source_sha256": adapter_hash,
        "dataset_id": args.dataset_id,
        "diagnostic_id": diagnostic_id,
        "source": record_path(input_path),
        "source_sha256": sha256_file(input_path),
        "source_provenance_sha256": sha256_file(source_provenance_path),
        "source_prepared_manifest": record_path(prepared_manifest_path),
        "source_prepared_manifest_sha256": sha256_file(prepared_manifest_path),
        "source_complex_manifest": record_path(complex_manifest_path),
        "source_complex_manifest_sha256": sha256_file(complex_manifest_path),
        "source_checkpoint_profile": source_provenance.get("checkpoint_profile"),
        "source_checkpoint_sha256": source_provenance.get("checkpoint_sha256"),
        "aggregation": "arithmetic_mean_over_all_receptor_conformations",
        "scaling": (
            "none_at_aggregation; fit over training-complex embeddings within each fold"
        ),
        "expected_conformations": expected,
        "receptor_ensemble": str(receptor_ensemble_path.relative_to(REPO_ROOT)),
        "receptor_ensemble_sha256": receptor_ensemble_hash,
        "n_ligands": len(ordered_ligands),
        "n_incomplete": len(set(incomplete.index.astype(str)) | set(wrong_ensembles)),
        "n_source_failed": n_failed,
        **observed_ifp_summary,
        **observed_geometry_summary,
        "ifp_error_policy": source_provenance["ifp_error_policy"],
        "zero_ifp_policy": source_provenance["zero_ifp_policy"],
        "output": str(output_path.relative_to(REPO_ROOT)),
        "output_sha256": sha256_file(output_path),
        "runtime_versions": versions,
    }
    atomic_json(output_path.with_suffix(".provenance.json"), metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
