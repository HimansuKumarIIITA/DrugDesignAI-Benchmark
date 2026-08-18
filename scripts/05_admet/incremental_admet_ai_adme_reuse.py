#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Reuse prior ADMET-AI raw predictions and predict only missing molecules.

This wrapper is designed for the existing 12-tool toxicity project. It:
1. uses a supplied molecule-level validity table as the authoritative cohort;
2. optionally restricts to the same common-target cohort used for toxicity;
3. inventories prior ADMET-AI CSV/TSV files under the benchmarking root;
4. recovers molecule-level raw ADME endpoints when available;
5. predicts only canonical SMILES lacking a complete ADME panel;
6. writes coverage/conflict audits; and
7. calls admet_ai_adme_pipeline.py to calculate and plot ADME results.

The companion ADME pipeline is loaded from the same task-domain directory.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ADME_SCRIPT_DIR = Path(__file__).resolve().parent
if str(ADME_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(ADME_SCRIPT_DIR))

try:
    import admet_ai_adme_pipeline as base
except ImportError as exc:
    raise SystemExit(
        "Required module not found beside this script: admet_ai_adme_pipeline.py"
    ) from exc

DEFAULT_INPUT = None
DEFAULT_EXISTING_ROOT = None
DEFAULT_TOXICITY_OUTPUTS = None
DEFAULT_OUTDIR = None

STANDARD_COLUMN = {
    key: aliases[0]
    for key, aliases in base.ENDPOINT_ALIASES.items()
}
REQUIRED_ENDPOINT_KEYS = list(base.ENDPOINT_ALIASES)
SMILES_ALIASES = [
    "prediction_smiles", "canonical_smiles", "smiles", "SMILES",
    "input_smiles", "generated_smiles", "smiles_input",
]

# Aggregated toxicity tables and summaries cannot recover molecule-level raw
# ADME values, so they are excluded from raw-prediction discovery.
EXCLUDED_NAME_TERMS = {
    "burden", "summary", "prevalence", "matrix", "statistics", "audit",
    "inventory", "harmonization", "cohort", "target_level", "tool_summary",
    "toxicity_only", "molecule_level_combined", "plot_data", "rank",
}

# ADMET-AI predictions written through different CSV/chunk workflows can differ
# in the last few floating-point digits.  These tolerances identify numerical
# noise without hiding scientifically meaningful disagreements.
CONFLICT_RTOL = 1e-5
CONFLICT_ATOL = 1e-6


def split_conflict_audit(conflicts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate material disagreements from harmless numeric round-off."""
    if conflicts.empty or not {"minimum", "maximum"}.issubset(conflicts.columns):
        return conflicts.copy(), pd.DataFrame(columns=conflicts.columns)

    minimum = pd.to_numeric(conflicts["minimum"], errors="coerce").to_numpy(float)
    maximum = pd.to_numeric(conflicts["maximum"], errors="coerce").to_numpy(float)
    close = np.isclose(
        minimum, maximum, rtol=CONFLICT_RTOL, atol=CONFLICT_ATOL, equal_nan=True
    )
    material = conflicts.loc[~close].copy()
    numerical_noise = conflicts.loc[close].copy()

    for table in (material, numerical_noise):
        if not table.empty:
            table_minimum = pd.to_numeric(table["minimum"], errors="coerce")
            table_maximum = pd.to_numeric(table["maximum"], errors="coerce")
            table["absolute_range"] = (table_maximum - table_minimum).abs()
            denominator = np.maximum(
                np.maximum(table_minimum.abs(), table_maximum.abs()),
                CONFLICT_ATOL,
            )
            table["relative_range"] = table["absolute_range"] / denominator
    return material, numerical_noise


def write_classified_conflicts(conflicts: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    """Write both conflict classes and return only material conflicts."""
    material, numerical_noise = split_conflict_audit(conflicts)
    material.to_csv(
        outdir / "existing_ADMETAI_material_prediction_conflicts.tsv",
        sep="\t", index=False,
    )
    numerical_noise.to_csv(
        outdir / "existing_ADMETAI_numerical_noise_differences.tsv",
        sep="\t", index=False,
    )
    print(
        f"Existing endpoint differences: {len(conflicts):,} total; "
        f"{len(numerical_noise):,} numerical-noise; "
        f"{len(material):,} material "
        f"(rtol={CONFLICT_RTOL:g}, atol={CONFLICT_ATOL:g})."
    )
    return material


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def find_smiles_column(columns: list[str]) -> str | None:
    lookup = {normalize(col): col for col in columns}
    for alias in SMILES_ALIASES:
        if normalize(alias) in lookup:
            return lookup[normalize(alias)]
    return None


def canonicalize_smiles(values: pd.Series) -> pd.Series:
    from rdkit import Chem

    cache: dict[str, str | None] = {}

    def convert(value):
        if pd.isna(value):
            return pd.NA
        text = str(value).strip()
        if not text:
            return pd.NA
        if text not in cache:
            try:
                mol = Chem.MolFromSmiles(text)
                cache[text] = Chem.MolToSmiles(mol, canonical=True) if mol else None
            except Exception:
                cache[text] = None
        return cache[text] if cache[text] is not None else pd.NA

    return values.map(convert).astype("string")


def load_common_targets(path: Path | None) -> set[str] | None:
    if path is None or not path.exists():
        return None
    targets = {
        line.strip()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    }
    if not targets:
        raise ValueError(f"Common-target file is empty: {path}")
    return targets


def prepare_authoritative_cohort(
    input_csv: Path,
    common_targets_file: Path | None,
    outdir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    all_rows, valid = base.load_base(input_csv)
    common_targets = load_common_targets(common_targets_file)

    if common_targets is not None:
        before = len(all_rows)
        all_rows = all_rows[all_rows["target_id"].astype(str).isin(common_targets)].copy()
        valid = valid[valid["target_id"].astype(str).isin(common_targets)].copy()
        print(
            f"Applied common-target cohort: {len(common_targets):,} targets; "
            f"{before:,} -> {len(all_rows):,} molecule rows"
        )
    else:
        print("No common-target filter applied; using every target in the master CSV.")

    cohort_path = outdir / "Figure2_molecule_level_validity_ADME_cohort.csv"
    all_rows.to_csv(cohort_path, index=False)
    return all_rows, valid, cohort_path


def candidate_files(root: Path, outdir: Path) -> list[Path]:
    candidates = []
    for suffix in ("*.csv", "*.tsv"):
        for path in root.rglob(suffix):
            text = str(path).lower()
            name = path.name.lower()
            if "admet" not in text:
                continue
            if outdir in path.parents:
                continue
            if any(term in name for term in EXCLUDED_NAME_TERMS):
                continue
            candidates.append(path)
    return sorted(set(candidates))


def inspect_candidate(path: Path) -> dict:
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    record = {
        "file": str(path),
        "size_mb": path.stat().st_size / 1024**2,
        "status": "rejected",
        "smiles_column": None,
        "resolved_endpoint_count": 0,
        "resolved_endpoints": "",
        "error": "",
    }
    try:
        header = pd.read_csv(path, sep=sep, nrows=0)
        columns = [str(col).strip() for col in header.columns]
        smiles_col = find_smiles_column(columns)
        resolved = {
            key: base.resolve_endpoint(columns, aliases)
            for key, aliases in base.ENDPOINT_ALIASES.items()
        }
        resolved = {key: col for key, col in resolved.items() if col}
        record.update({
            "smiles_column": smiles_col,
            "resolved_endpoint_count": len(resolved),
            "resolved_endpoints": ";".join(sorted(resolved)),
        })
        # Require molecule-level SMILES and at least three non-toxicity ADME endpoints.
        if smiles_col and len(resolved) >= 3:
            record["status"] = "accepted_raw_prediction_table"
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def read_raw_prediction_table(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    header = pd.read_csv(path, sep=sep, nrows=0)
    columns = [str(col).strip() for col in header.columns]
    smiles_col = find_smiles_column(columns)
    resolved = {
        key: base.resolve_endpoint(columns, aliases)
        for key, aliases in base.ENDPOINT_ALIASES.items()
    }
    resolved = {key: col for key, col in resolved.items() if col}
    usecols = list(dict.fromkeys([smiles_col, *resolved.values()]))
    raw = pd.read_csv(path, sep=sep, usecols=usecols, low_memory=False)
    raw.columns = [str(col).strip() for col in raw.columns]
    out = pd.DataFrame({"source_smiles": raw[smiles_col]})
    out["prediction_smiles"] = canonicalize_smiles(out["source_smiles"])
    for key, source_col in resolved.items():
        out[STANDARD_COLUMN[key]] = pd.to_numeric(raw[source_col], errors="coerce")
    out = out[out["prediction_smiles"].notna()].copy()
    out["existing_source_file"] = str(path)
    return out, resolved


def recover_existing_predictions(
    existing_root: Path,
    outdir: Path,
    rescan_existing: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cached_predictions = outdir / "ADMET_AI_existing_predictions_recovered.csv"
    cached_inventory = outdir / "existing_ADMETAI_file_inventory.tsv"
    cached_conflicts = outdir / "existing_ADMETAI_prediction_conflicts.tsv"
    if (
        not rescan_existing
        and cached_predictions.exists()
        and cached_inventory.exists()
    ):
        print("Reusing cached existing-prediction inventory and recovery outputs.")
        existing = pd.read_csv(cached_predictions, low_memory=False)
        inventory = pd.read_csv(cached_inventory, sep="\t", low_memory=False)
        if cached_conflicts.exists() and cached_conflicts.stat().st_size > 1:
            try:
                conflicts = pd.read_csv(cached_conflicts, sep="\t", low_memory=False)
            except pd.errors.EmptyDataError:
                conflicts = pd.DataFrame()
        else:
            conflicts = pd.DataFrame()
        material_conflicts = write_classified_conflicts(conflicts, outdir)
        return existing, inventory, material_conflicts

    files = candidate_files(existing_root, outdir)
    print(f"Potential ADMET files found: {len(files):,}")
    inventory_rows = [inspect_candidate(path) for path in files]
    inventory = pd.DataFrame(inventory_rows)
    inventory.to_csv(outdir / "existing_ADMETAI_file_inventory.tsv", sep="\t", index=False)

    accepted = inventory.loc[
        inventory["status"].eq("accepted_raw_prediction_table"), "file"
    ].tolist()
    print(f"Accepted raw molecule-level prediction tables: {len(accepted):,}")

    parts = []
    read_audit = []
    for idx, filename in enumerate(accepted, 1):
        path = Path(filename)
        try:
            table, resolved = read_raw_prediction_table(path)
            parts.append(table)
            read_audit.append({
                "file": str(path), "status": "read", "rows": len(table),
                "unique_smiles": table["prediction_smiles"].nunique(),
                "endpoint_count": len(resolved),
                "endpoints": ";".join(sorted(resolved)), "error": "",
            })
            print(f"[{idx}/{len(accepted)}] Recovered {len(table):,} rows: {path}")
        except Exception as exc:
            read_audit.append({
                "file": str(path), "status": "failed", "rows": 0,
                "unique_smiles": 0, "endpoint_count": 0, "endpoints": "",
                "error": f"{type(exc).__name__}: {exc}",
            })

    read_audit_df = pd.DataFrame(read_audit)
    read_audit_df.to_csv(outdir / "existing_ADMETAI_read_audit.tsv", sep="\t", index=False)
    if not parts:
        empty = pd.DataFrame(columns=["prediction_smiles"])
        return empty, inventory, pd.DataFrame()

    stacked = pd.concat(parts, ignore_index=True, sort=False)
    endpoint_cols = [STANDARD_COLUMN[key] for key in REQUIRED_ENDPOINT_KEYS]
    endpoint_cols = [col for col in endpoint_cols if col in stacked.columns]

    # Preserve every duplicated numeric difference in the raw audit. A separate
    # tolerance-based classification decides which disagreements are material.
    conflict_rows = []
    grouped = stacked.groupby("prediction_smiles", observed=True)
    for smiles, group in grouped:
        for col in endpoint_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna().unique()
            if len(values) > 1 and np.nanmax(values) != np.nanmin(values):
                conflict_rows.append({
                    "prediction_smiles": smiles,
                    "endpoint": col,
                    "n_distinct_values": len(values),
                    "minimum": float(np.nanmin(values)),
                    "maximum": float(np.nanmax(values)),
                    "source_files": ";".join(sorted(group["existing_source_file"].unique())),
                })
    conflicts = pd.DataFrame(conflict_rows)
    conflicts.to_csv(outdir / "existing_ADMETAI_prediction_conflicts.tsv", sep="\t", index=False)
    material_conflicts = write_classified_conflicts(conflicts, outdir)

    # Coalesce duplicates endpoint-wise using the first non-null value.
    def first_valid(series):
        values = series.dropna()
        return values.iloc[0] if len(values) else np.nan

    existing = grouped[endpoint_cols].agg(first_valid).reset_index()
    source_map = grouped["existing_source_file"].agg(
        lambda x: ";".join(sorted(set(x.astype(str))))
    ).reset_index()
    existing = existing.merge(source_map, on="prediction_smiles", how="left")
    existing.to_csv(outdir / "ADMET_AI_existing_predictions_recovered.csv", index=False)
    return existing, inventory, material_conflicts


def endpoint_completeness(df: pd.DataFrame) -> pd.Series:
    required_cols = [STANDARD_COLUMN[key] for key in REQUIRED_ENDPOINT_KEYS]
    present = [col for col in required_cols if col in df.columns]
    if not present:
        return pd.Series(False, index=df.index)
    # A molecule is complete only when every requested endpoint column exists
    # and is non-null. Missing endpoint columns therefore force recalculation.
    if len(present) != len(required_cols):
        return pd.Series(False, index=df.index)
    return df[present].notna().all(axis=1)


def predict_missing(
    missing_smiles: list[str],
    outdir: Path,
    batch_size: int,
) -> pd.DataFrame:
    if not missing_smiles:
        print("No missing molecules: existing raw predictions provide complete ADME coverage.")
        return pd.DataFrame(columns=["prediction_smiles"])

    try:
        from admet_ai import ADMETModel
    except ImportError as exc:
        raise SystemExit("Install ADMET-AI with: pip install admet-ai") from exc

    parts_dir = outdir / "missing_prediction_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    model = ADMETModel()
    n_parts = math.ceil(len(missing_smiles) / batch_size)

    for part_idx, start in enumerate(range(0, len(missing_smiles), batch_size), 1):
        part_path = parts_dir / f"missing_admet_part_{part_idx:05d}.csv"
        if part_path.exists() and part_path.stat().st_size > 100:
            print(f"[{part_idx}/{n_parts}] Reusing checkpoint {part_path.name}")
            continue
        batch = missing_smiles[start : start + batch_size]
        print(f"[{part_idx}/{n_parts}] Predicting {len(batch):,} missing SMILES")
        pred = pd.DataFrame(model.predict(smiles=batch))
        if len(pred) != len(batch):
            raise RuntimeError(f"Prediction count mismatch: {len(pred)} != {len(batch)}")
        index_values = pred.index.astype(str).tolist()
        pred.insert(
            0, "prediction_smiles",
            index_values if set(index_values) == set(batch) else batch,
        )
        pred.to_csv(part_path, index=False)

    raw_new = pd.concat(
        [pd.read_csv(parts_dir / f"missing_admet_part_{i:05d}.csv", low_memory=False)
         for i in range(1, n_parts + 1)],
        ignore_index=True,
    )
    raw_new = raw_new.drop_duplicates("prediction_smiles", keep="first")

    # Standardize endpoint names so recovered and new predictions can be combined.
    resolved = {
        key: base.resolve_endpoint(list(raw_new.columns), aliases)
        for key, aliases in base.ENDPOINT_ALIASES.items()
    }
    standardized = pd.DataFrame({"prediction_smiles": raw_new["prediction_smiles"]})
    for key, source_col in resolved.items():
        if source_col:
            standardized[STANDARD_COLUMN[key]] = pd.to_numeric(
                raw_new[source_col], errors="coerce"
            )
    standardized["existing_source_file"] = "incremental_ADMET_AI_prediction"
    standardized.to_csv(outdir / "ADMET_AI_new_missing_predictions.csv", index=False)
    return standardized


def combine_existing_and_new(
    master_smiles: list[str],
    existing: pd.DataFrame,
    new: pd.DataFrame,
    outdir: Path,
) -> pd.DataFrame:
    all_endpoint_cols = [STANDARD_COLUMN[key] for key in REQUIRED_ENDPOINT_KEYS]
    frames = []
    for frame, priority in [(new, 0), (existing, 1)]:
        if frame is not None and not frame.empty:
            temp = frame.copy()
            temp["source_priority"] = priority
            frames.append(temp)
    if not frames:
        raise RuntimeError("No existing or newly predicted ADMET-AI rows are available.")

    stacked = pd.concat(frames, ignore_index=True, sort=False)
    stacked = stacked.sort_values("source_priority")
    combined_rows = []
    for smiles, group in stacked.groupby("prediction_smiles", observed=True):
        row = {"prediction_smiles": smiles}
        for col in all_endpoint_cols:
            if col in group.columns:
                values = pd.to_numeric(group[col], errors="coerce").dropna()
                row[col] = values.iloc[0] if len(values) else np.nan
            else:
                row[col] = np.nan
        row["prediction_origin"] = (
            "incremental" if (group["source_priority"] == 0).any() else "reused_existing"
        )
        combined_rows.append(row)
    combined = pd.DataFrame(combined_rows)
    combined = pd.DataFrame({"prediction_smiles": master_smiles}).merge(
        combined, on="prediction_smiles", how="left", validate="one_to_one"
    )
    combined.to_csv(outdir / "ADMET_AI_unique_smiles_predictions_complete.csv", index=False)
    return combined


def write_coverage_audit(
    valid: pd.DataFrame,
    existing: pd.DataFrame,
    missing_set: set[str],
    combined: pd.DataFrame,
    outdir: Path,
):
    master_unique = set(valid["prediction_smiles"].unique())
    existing_unique = set(existing.get("prediction_smiles", pd.Series(dtype=str)).dropna())
    complete_mask = endpoint_completeness(combined)
    complete_unique = set(combined.loc[complete_mask, "prediction_smiles"])
    rows = [{
        "master_valid_molecule_rows": len(valid),
        "master_unique_smiles": len(master_unique),
        "existing_raw_unique_smiles_recovered": len(master_unique & existing_unique),
        "unique_smiles_submitted_incrementally": len(missing_set),
        "final_complete_unique_smiles": len(master_unique & complete_unique),
        "final_complete_coverage_percent": (
            100 * len(master_unique & complete_unique) / len(master_unique)
            if master_unique else np.nan
        ),
    }]
    pd.DataFrame(rows).to_csv(outdir / "ADMET_AI_incremental_coverage_audit.tsv", sep="\t", index=False)

    by_tool = []
    complete_lookup = combined.set_index("prediction_smiles").index[complete_mask]
    complete_lookup = set(complete_lookup)
    for tool, group in valid.groupby("tool", observed=True):
        unique = set(group["prediction_smiles"])
        by_tool.append({
            "tool": tool,
            "valid_molecule_rows": len(group),
            "unique_smiles": len(unique),
            "complete_unique_smiles": len(unique & complete_lookup),
            "complete_coverage_percent": 100 * len(unique & complete_lookup) / len(unique),
        })
    pd.DataFrame(by_tool).to_csv(
        outdir / "ADMET_AI_incremental_coverage_by_tool.tsv", sep="\t", index=False
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Harmonized molecule-level input CSV or CSV.GZ")
    parser.add_argument("--existing-root", type=Path, required=True, help="Root directory searched for compatible existing ADMET-AI predictions")
    parser.add_argument("--toxicity-outputs", type=Path, required=True, help="Directory containing existing toxicity-analysis outputs")
    parser.add_argument("--common-target-file", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, required=True, help="Directory for incremental predictions, audits and combined outputs")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument(
        "--rescan-existing", action="store_true",
        help="Ignore cached inventory/recovery files and scan existing ADMET files again.",
    )
    parser.add_argument(
        "--allow-existing-conflicts", action="store_true",
        help="Continue even when overlapping raw files have material disagreements.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    common_file = args.common_target_file
    if common_file is None:
        candidate = args.toxicity_outputs / "ADMETAI_12_tools_common_targets.txt"
        common_file = candidate if candidate.exists() else None

    all_rows, valid, cohort_csv = prepare_authoritative_cohort(
        args.input, common_file, args.outdir
    )
    existing, inventory, conflicts = recover_existing_predictions(
        args.existing_root, args.outdir, rescan_existing=args.rescan_existing
    )
    if args.inventory_only:
        print("Inventory-only mode complete. Review existing_ADMETAI_file_inventory.tsv")
        return
    # Do not choose arbitrarily between materially different cached predictions.
    # Recalculate each affected SMILES once with the current ADMET-AI environment,
    # alongside molecules that have no complete cached prediction.
    conflict_smiles: set[str] = set()
    if not conflicts.empty:
        conflict_smiles = set(
            conflicts["prediction_smiles"].dropna().astype(str).unique()
        )
        pd.DataFrame({"prediction_smiles": sorted(conflict_smiles)}).to_csv(
            args.outdir / "ADMET_AI_material_conflict_smiles_to_recalculate.csv",
            index=False,
        )
        if args.allow_existing_conflicts:
            print(
                f"WARNING: retaining cached values for {len(conflict_smiles):,} SMILES "
                "with material conflicts because --allow-existing-conflicts was used."
            )
            conflict_smiles.clear()
        else:
            print(
                f"Recalculating {len(conflict_smiles):,} materially conflicting SMILES "
                "with the current ADMET-AI model instead of selecting an old source."
            )

    master_smiles = sorted(valid["prediction_smiles"].unique().tolist())
    existing_master = pd.DataFrame({"prediction_smiles": master_smiles}).merge(
        existing, on="prediction_smiles", how="left"
    )
    complete_existing = endpoint_completeness(existing_master)
    if conflict_smiles:
        complete_existing &= ~existing_master["prediction_smiles"].isin(conflict_smiles)
    missing_smiles = existing_master.loc[
        ~complete_existing, "prediction_smiles"
    ].tolist()
    pd.DataFrame({"prediction_smiles": missing_smiles}).to_csv(
        args.outdir / "ADMET_AI_missing_smiles_to_predict.csv", index=False
    )
    print(f"Master unique SMILES: {len(master_smiles):,}")
    print(f"Complete existing predictions: {int(complete_existing.sum()):,}")
    print(f"SMILES requiring incremental prediction: {len(missing_smiles):,}")

    new = predict_missing(missing_smiles, args.outdir, args.batch_size)
    combined = combine_existing_and_new(
        master_smiles, existing, new, args.outdir
    )
    write_coverage_audit(
        valid, existing, set(missing_smiles), combined, args.outdir
    )

    # Reuse the plotting/scoring implementation from the companion pipeline.
    base.analyze_and_plot(
        cohort_csv,
        args.outdir / "ADMET_AI_unique_smiles_predictions_complete.csv",
        args.outdir,
    )
    print("Incremental reuse and ADME analysis completed successfully.")


if __name__ == "__main__":
    main()
