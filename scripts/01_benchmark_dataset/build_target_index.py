#!/usr/bin/env python3
"""Build the benchmark target index and explicit cohort membership files."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGETS = REPO_ROOT / "data/01_benchmark_dataset/target_assets"
DEFAULT_MOLECULES = (
    REPO_ROOT
    / "data/03_smiles_standardization_and_measurements/standardized_molecules"
    / "combined/all_12_models_generated_molecules.csv.gz"
)
DEFAULT_OUTPUT = REPO_ROOT / "data/01_benchmark_dataset/metadata/target_index.tsv"
DEFAULT_COHORT_DIR = REPO_ROOT / "data/01_benchmark_dataset/cohorts"

ARCHIVE_BY_COHORT = {
    "AlignDockBench": "AlignDockBench_61_systems.tar.gz",
    "PoseBusters": "PoseBusters_40_systems.tar.gz",
    "PLINDER": "PLINDER_75_systems.tar.gz",
}


def repository_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def molecule_release_targets(path: Path) -> tuple[set[str], dict[str, set[str]]]:
    targets: set[str] = set()
    workflows: dict[str, set[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            target_id = row["target_id"]
            workflow = row["tool"]
            targets.add(target_id)
            workflows.setdefault(target_id, set()).add(workflow)
    return targets, workflows


def source_identifier(metadata: dict) -> str:
    return str(
        metadata.get("source_target_id")
        or metadata.get("source_system_id")
        or ""
    )


def pdb_identifier(source_id: str) -> str:
    return source_id.split("_", 1)[0].lower() if source_id else ""


def optional_path(target_dir: Path, name: str) -> str:
    path = target_dir / name
    return repository_path(path) if path.is_file() else ""


def build_row(
    target_dir: Path,
    release_targets: set[str],
    release_workflows: dict[str, set[str]],
) -> dict[str, object]:
    metadata_path = target_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    target_id = target_dir.name
    cohort = str(metadata.get("cohort", ""))
    source_id = source_identifier(metadata)
    extra_metadata = sorted(
        repository_path(path)
        for path in target_dir.glob("*metadata.json")
        if path.name != "metadata.json"
    )
    extra_metadata.extend(
        repository_path(path)
        for path in sorted(target_dir.glob("*_annotations.json"))
    )
    special_case = ""
    if target_id == "PL_5ohe__2__1.C_1.D__1.N_1.O":
        special_case = (
            "Retained benchmark target; Fe-N dative coordination can block "
            "RDKit ligand preprocessing for some workflows."
        )
    return {
        "target_id": target_id,
        "cohort": cohort,
        "source_target_id": source_id,
        "pdb_id": pdb_identifier(source_id),
        "archive_name": ARCHIVE_BY_COHORT.get(cohort, ""),
        "target_asset_directory": repository_path(target_dir),
        "protein_pdb_path": optional_path(target_dir, "protein.pdb"),
        "reference_ligand_path": optional_path(target_dir, "ligand.sdf"),
        "pocket_asset_path": optional_path(target_dir, "cavity.as"),
        "explicit_generation_pocket_pdb_path": optional_path(target_dir, "pocket.pdb"),
        "metadata_path": repository_path(metadata_path),
        "additional_metadata_paths": ";".join(extra_metadata),
        "target_file_count": sum(1 for path in target_dir.rglob("*") if path.is_file()),
        "in_current_standardized_molecule_release": (
            "true" if target_id in release_targets else "false"
        ),
        "current_release_workflow_count": len(release_workflows.get(target_id, set())),
        "special_case": special_case,
    }


def write_lines(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{value}\n" for value in values), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets-root", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--molecule-table", type=Path, default=DEFAULT_MOLECULES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cohort-dir", type=Path, default=DEFAULT_COHORT_DIR)
    args = parser.parse_args()

    release_targets, release_workflows = molecule_release_targets(args.molecule_table)
    target_dirs = sorted(path for path in args.targets_root.iterdir() if path.is_dir())
    rows = [build_row(path, release_targets, release_workflows) for path in target_dirs]
    if len(rows) != 176:
        raise RuntimeError(f"Expected 176 target directories; observed {len(rows)}")

    indexed_targets = {str(row["target_id"]) for row in rows}
    unknown_release_targets = release_targets - indexed_targets
    if unknown_release_targets:
        raise RuntimeError(
            "Molecule release contains targets absent from target assets: "
            + ", ".join(sorted(unknown_release_targets))
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    all_targets = sorted(indexed_targets)
    current_targets = sorted(release_targets)
    missing_targets = sorted(indexed_targets - release_targets)
    write_lines(args.cohort_dir / "all_176_benchmark_targets.txt", all_targets)
    write_lines(
        args.cohort_dir / "current_97_standardized_molecule_targets.txt",
        current_targets,
    )
    write_lines(
        args.cohort_dir / "targets_without_current_standardized_molecules.txt",
        missing_targets,
    )
    print(f"Wrote {args.output}: {len(rows)} targets")
    print(f"Current standardized-molecule cohort: {len(current_targets)} targets")
    print(f"Targets without current standardized molecules: {len(missing_targets)}")


if __name__ == "__main__":
    main()
