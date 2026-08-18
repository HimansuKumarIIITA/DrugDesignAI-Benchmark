#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Export compact, standardized SMILES tables for the GitHub benchmark."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


TOOL_ORDER = [
    "TargetDiff",
    "Pocket2Mol",
    "FlowMol",
    "DrugFlow",
    "PFM",
    "ShEPhERD",
    "FLOWR",
    "SynFormer",
    "ReaSyn",
    "REINVENT4",
    "PrexSyn",
    "MolJO",
]

TOOL_ALIASES = {
    "MolJo": "MolJO",
    "Moljo": "MolJO",
    "Shepherd": "ShEPhERD",
    "SHEPHERD": "ShEPhERD",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def safe_filename(name: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in name
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="ADMET_AI_ADME_molecule_level_scores.csv",
    )

    parser.add_argument(
        "--outdir",
        type=Path,
        required=True,
        help="Output directory for per-workflow compact SMILES files",
    )

    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help=(
            "Manifest path; defaults to generated_molecule_manifest.tsv "
            "beside the by-workflow output directory"
        ),
    )

    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = (
        args.manifest_output
        if args.manifest_output is not None
        else args.outdir.parent / "generated_molecule_manifest.tsv"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(args.input, low_memory=False)

    required = {
        "tool",
        "target_id",
        "molecule_id",
        "prediction_smiles",
    }

    missing = required - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Required columns are missing: {sorted(missing)}"
        )

    dataframe["tool"] = dataframe["tool"].replace(TOOL_ALIASES)

    dataframe["prediction_smiles"] = (
        dataframe["prediction_smiles"]
        .astype("string")
        .str.strip()
    )

    valid = dataframe[
        dataframe["prediction_smiles"].notna()
        & dataframe["prediction_smiles"].ne("")
    ].copy()

    # Keep only information needed to identify each generated molecule.
    output_columns = [
        "tool",
        "target_id",
        "molecule_id",
        "prediction_smiles",
    ]

    # Retain useful provenance columns when available.
    optional_columns = [
        "source_row",
        "source_file",
    ]

    output_columns.extend(
        column
        for column in optional_columns
        if column in valid.columns
    )

    compact = valid[output_columns].copy()

    compact = compact.rename(
        columns={"prediction_smiles": "canonical_smiles"}
    )

    compact = compact.drop_duplicates(
        subset=["tool", "target_id", "molecule_id"],
        keep="first",
    )

    compact = compact.sort_values(
        ["tool", "target_id", "molecule_id"],
        kind="stable",
    )

    combined_dir = args.outdir.parent / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    combined_csv = (
        combined_dir
        / "all_12_models_generated_molecules.csv.gz"
    )

    compact.to_csv(
        combined_csv,
        index=False,
        compression="gzip",
    )

    tools_present = [
        tool
        for tool in TOOL_ORDER
        if tool in set(compact["tool"])
    ]

    extra_tools = sorted(
        set(compact["tool"]) - set(tools_present)
    )

    tools_present.extend(extra_tools)

    manifest_records = []

    for tool in tools_present:
        subset = compact[compact["tool"].eq(tool)].copy()

        file_name = (
            f"{safe_filename(tool)}_generated_molecules.csv.gz"
        )

        output_path = args.outdir / file_name

        subset.to_csv(
            output_path,
            index=False,
            compression="gzip",
        )

        # Standard .smi file:
        # column 1 = SMILES
        # column 2 = molecule identifier
        # column 3 = target identifier
        smi_path = (
            args.outdir
            / f"{safe_filename(tool)}_generated_molecules.smi.gz"
        )

        subset[
            ["canonical_smiles", "molecule_id", "target_id"]
        ].to_csv(
            smi_path,
            sep="\t",
            index=False,
            header=False,
            compression="gzip",
        )

        manifest_records.append(
            {
                "tool": tool,
                "molecule_rows": len(subset),
                "unique_smiles": subset[
                    "canonical_smiles"
                ].nunique(),
                "targets": subset["target_id"].nunique(),
                "csv_file": str(output_path.name),
                "csv_size_bytes": output_path.stat().st_size,
                "csv_sha256": sha256_file(output_path),
                "smi_file": str(smi_path.name),
                "smi_size_bytes": smi_path.stat().st_size,
                "smi_sha256": sha256_file(smi_path),
            }
        )

        print(
            f"{tool:12s} "
            f"rows={len(subset):,} "
            f"unique_smiles="
            f"{subset['canonical_smiles'].nunique():,} "
            f"targets={subset['target_id'].nunique():,}"
        )

    manifest = pd.DataFrame(manifest_records)

    manifest.to_csv(
        manifest_path,
        sep="\t",
        index=False,
    )

    print(f"\nCombined file: {combined_csv}")
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()