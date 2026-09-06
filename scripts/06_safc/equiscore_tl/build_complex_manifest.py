#!/usr/bin/env python3
"""Build portable complex manifests for training or generated candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    safe_identifier,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    subparsers = parser.add_subparsers(dest="kind", required=True)

    subparsers.add_parser("training")
    subparsers.add_parser("candidate")
    return parser.parse_args()


def _assert_relative(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column not in frame:
            continue
        unsafe = (
            frame[column]
            .fillna("")
            .astype(str)
            .map(
                lambda value: (
                    bool(value)
                    and (Path(value).is_absolute() or ".." in Path(value).parts)
                )
            )
        )
        if unsafe.any():
            raise ValueError(
                f"{column} contains an absolute or escaping path; "
                "manifests must remain portable"
            )


def _check_coverage(
    frame: pd.DataFrame,
    expected: int,
    expected_receptors: dict[tuple[str, str], str],
) -> None:
    counts = frame.groupby("ligand_id", sort=False)["complex_id"].count()
    bad = counts[counts != expected]
    if not bad.empty:
        raise ValueError(
            f"{len(bad)} ligands do not have exactly {expected} complexes; "
            f"first examples: {bad.head().to_dict()}"
        )
    duplicates = frame.duplicated(["ligand_id", "state_arm", "receptor_id"])
    if duplicates.any():
        raise ValueError("Duplicate ligand/state/receptor combinations found")
    observed_by_ligand = {
        str(ligand_id): {
            (str(row.state_arm), str(row.receptor_id)): str(Path(row.receptor_pdb))
            for row in group.itertuples(index=False)
        }
        for ligand_id, group in frame.groupby("ligand_id", sort=False)
    }
    mismatched = [
        ligand_id
        for ligand_id, observed in observed_by_ligand.items()
        if observed != expected_receptors
    ]
    if mismatched:
        raise ValueError(
            "Ligands do not use the exact selected receptor ensemble; "
            f"first examples: {mismatched[:5]}"
        )


def _require_nonempty(frame: pd.DataFrame, columns: set[str], source: Path) -> None:
    if frame.empty:
        raise ValueError(f"{source} contains no rows")
    for column in columns:
        if (
            frame[column].isna().any()
            or frame[column].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"{source} contains empty {column} values")


def _require_same_ligand_ids(docking: pd.DataFrame, labels: pd.DataFrame) -> None:
    docking_ids = set(docking["inchikey"].astype(str))
    label_ids = set(labels["inchikey"].astype(str))
    if docking_ids != label_ids:
        raise ValueError(
            "Training docking records and labels must contain exactly the same ligands"
        )


def _training(config: dict) -> tuple[pd.DataFrame, Path, list[Path]]:
    docking_path = repo_path(config["inputs"]["training_docking_records"])
    labels_path = repo_path(config["inputs"]["labels"])
    docking = pd.read_csv(docking_path)
    labels = pd.read_csv(labels_path)
    require_columns(
        docking.columns,
        {"inchikey", "receptor", "state_arm", "receptor_pdb", "pose_pdbqt"},
        docking_path,
    )
    require_columns(labels.columns, {"inchikey", "smiles_canon", "label"}, labels_path)
    _require_nonempty(
        docking,
        {"inchikey", "receptor", "state_arm", "receptor_pdb", "pose_pdbqt"},
        docking_path,
    )
    _require_nonempty(labels, {"inchikey", "smiles_canon", "label"}, labels_path)
    if labels["inchikey"].duplicated().any():
        raise ValueError("Training labels contain duplicate inchikey values")
    _require_same_ligand_ids(docking, labels)
    numeric_labels = pd.to_numeric(labels["label"], errors="raise")
    if not set(numeric_labels.unique()).issubset({0, 1}):
        raise ValueError("Only the retained binary label values 0 and 1 are accepted")

    merged = docking.merge(
        labels[["inchikey", "smiles_canon", "label"]],
        on="inchikey",
        how="left",
        validate="many_to_one",
    )
    if merged[["smiles_canon", "label"]].isna().any().any():
        raise ValueError(
            "Docking records contain ligand IDs absent from the label table"
        )
    output = pd.DataFrame(
        {
            "entity_kind": "training",
            "ligand_id": merged["inchikey"].astype(str),
            "canonical_smiles": merged["smiles_canon"].astype(str),
            "inchi_key": merged["inchikey"].astype(str),
            "label": merged["label"].astype(int),
            "state_arm": merged["state_arm"].astype(str),
            "receptor_id": merged["receptor"].astype(str),
            "receptor_pdb": merged["receptor_pdb"].astype(str),
            "pose_pdbqt": merged["pose_pdbqt"].astype(str),
            "pose_sdf": "",
            "vina_score": merged.get("vina_score", pd.Series("", index=merged.index)),
        }
    )
    destination = repo_path(config["inputs"]["training_complex_manifest"])
    return output, destination, [docking_path, labels_path]


def _candidate(config: dict) -> tuple[pd.DataFrame, Path, list[Path]]:
    candidate_path = repo_path(config["inputs"]["candidate_metadata"])
    receptor_path = repo_path(config["inputs"]["receptor_ensemble"])
    candidates = pd.read_csv(candidate_path)
    receptors = pd.read_csv(receptor_path)
    require_columns(
        candidates.columns,
        {"molecule_uid", "canonical_smiles", "inchi_key"},
        candidate_path,
    )
    require_columns(
        receptors.columns,
        {"receptor_id", "state_arm", "pdb_path"},
        receptor_path,
    )
    _require_nonempty(
        candidates,
        {"molecule_uid", "canonical_smiles", "inchi_key"},
        candidate_path,
    )
    _require_nonempty(
        receptors,
        {"receptor_id", "state_arm", "pdb_path"},
        receptor_path,
    )
    if candidates["molecule_uid"].duplicated().any():
        raise ValueError("Candidate manifest contains duplicate molecule_uid values")
    if receptors.duplicated(["state_arm", "receptor_id"]).any():
        raise ValueError("Receptor manifest contains duplicate state/receptor values")

    left = candidates.assign(_join_key=1)
    right = receptors.assign(_join_key=1)
    merged = left.merge(right, on="_join_key", how="inner", suffixes=("", "_receptor"))
    ligand_ids = merged["molecule_uid"].astype(str)
    pose_paths = [
        config["inputs"]["candidate_pose_pattern"].format(
            ligand_id=ligand_id,
            molecule_uid=ligand_id,
            state_arm=state_arm,
            receptor_id=receptor_id,
        )
        for ligand_id, state_arm, receptor_id in zip(
            ligand_ids, merged["state_arm"], merged["receptor_id"]
        )
    ]
    output = pd.DataFrame(
        {
            "entity_kind": "candidate",
            "ligand_id": ligand_ids,
            "canonical_smiles": merged["canonical_smiles"].astype(str),
            "inchi_key": merged["inchi_key"].astype(str),
            "label": "",
            "state_arm": merged["state_arm"].astype(str),
            "receptor_id": merged["receptor_id"].astype(str),
            "receptor_pdb": merged["pdb_path"].astype(str),
            "pose_pdbqt": pose_paths,
            "pose_sdf": "",
            "vina_score": "",
        }
    )
    destination = repo_path(config["inputs"]["candidate_complex_manifest"])
    return output, destination, [candidate_path, receptor_path]


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    frame, destination, sources = (
        _training(config) if args.kind == "training" else _candidate(config)
    )
    receptor_ensemble_path = repo_path(config["inputs"]["receptor_ensemble"])
    receptor_ensemble = pd.read_csv(receptor_ensemble_path)
    require_columns(
        receptor_ensemble.columns,
        {"receptor_id", "state_arm", "pdb_path"},
        receptor_ensemble_path,
    )
    _require_nonempty(
        receptor_ensemble,
        {"receptor_id", "state_arm", "pdb_path"},
        receptor_ensemble_path,
    )
    expected_receptors = {
        (str(row.state_arm), str(row.receptor_id)): str(Path(row.pdb_path))
        for row in receptor_ensemble.itertuples(index=False)
    }
    frame.insert(
        0,
        "complex_id",
        [
            safe_identifier(f"{ligand_id}__{state_arm}__{receptor_id}", "complex_id")
            for ligand_id, state_arm, receptor_id in zip(
                frame["ligand_id"], frame["state_arm"], frame["receptor_id"]
            )
        ],
    )
    if frame["complex_id"].duplicated().any():
        raise ValueError("Constructed complex_id values are not unique")
    _assert_relative(frame, ["receptor_pdb", "pose_pdbqt", "pose_sdf"])
    expected = int(config["inputs"]["expected_receptors_per_ligand"])
    if (
        len(receptor_ensemble) != expected
        or receptor_ensemble.duplicated(["state_arm", "receptor_id"]).any()
        or len(expected_receptors) != expected
    ):
        raise ValueError(
            "Selected receptor manifest must contain exactly "
            f"{expected} unique state/receptor rows"
        )
    _check_coverage(frame, expected, expected_receptors)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    sidecar = {
        "schema_version": 1,
        "backend_id": config["backend"]["id"],
        "entity_kind": args.kind,
        "config_path": str(config_path.relative_to(REPO_ROOT)),
        "config_sha256": sha256_file(config_path),
        "adapter_source_sha256": adapter_source_sha256(),
        "manifest_path": str(destination.relative_to(REPO_ROOT)),
        "manifest_sha256": sha256_file(destination),
        "rows": len(frame),
        "ligands": int(frame["ligand_id"].nunique()),
        "receptors_per_ligand": expected,
        "receptor_ensemble": str(receptor_ensemble_path.relative_to(REPO_ROOT)),
        "receptor_ensemble_sha256": sha256_file(receptor_ensemble_path),
        "sources": [
            {"path": record_path(source), "sha256": sha256_file(source)}
            for source in sources
        ],
        "paths_are_relative": True,
    }
    atomic_json(destination.with_suffix(".provenance.json"), sidecar)
    print(json.dumps(sidecar, indent=2))


if __name__ == "__main__":
    main()
