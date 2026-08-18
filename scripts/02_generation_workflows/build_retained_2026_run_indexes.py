#!/usr/bin/env python3
"""Build combined indexes from the retained July 2026 generation run tables."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable


METHODS = (
    "PFM",
    "MolJO",
    "FlowMol",
    "DrugFlow",
    "TargetDiff",
    "FLOWR",
    "Pocket2Mol",
    "PrexSyn",
    "ReaSyn",
    "REINVENT4_Mol2Mol",
    "ShEPhERD",
    "SynFormer",
)


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Missing header: {path}")
        return list(reader.fieldnames), list(reader)


def write_tsv(path: Path, fields: list[str], rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def combine(methods_root: Path, relative_path: str, *, drop_empty: bool = False) -> tuple[list[str], list[dict[str, str]]]:
    expected_fields: list[str] | None = None
    combined: list[dict[str, str]] = []
    for method in METHODS:
        fields, rows = read_tsv(methods_root / method / relative_path)
        if expected_fields is None:
            expected_fields = fields
        elif fields != expected_fields:
            raise ValueError(f"Schema mismatch for {method}/{relative_path}")
        if drop_empty:
            rows = [row for row in rows if any(row.values())]
        combined.extend(rows)
    if expected_fields is None:
        raise ValueError(f"No tables found for {relative_path}")
    return expected_fields, combined


def validate_summary(release_root: Path, run_rows: list[dict[str, str]], seed_rows: list[dict[str, str]]) -> None:
    _, summary_rows = read_tsv(release_root / "bundle_archive_summary.tsv")
    expected_runs = {row["method"]: int(row["run_records"]) for row in summary_rows}
    expected_seeds = {row["method"]: int(row["explicit_seed_records"]) for row in summary_rows}
    observed_runs = Counter(row["method"] for row in run_rows)
    observed_seeds = Counter(row["method"] for row in seed_rows)
    if observed_runs != Counter(expected_runs):
        raise ValueError(f"Run-count mismatch: observed={observed_runs}, expected={expected_runs}")
    if observed_seeds != Counter({key: value for key, value in expected_seeds.items() if value}):
        raise ValueError(f"Seed-count mismatch: observed={observed_seeds}, expected={expected_seeds}")

    method_target = Counter((row["method"], row["target_id"]) for row in run_rows)
    repeated = {key: count for key, count in method_target.items() if count > 1}
    if len(run_rows) != 2076 or len(method_target) != 2071:
        raise ValueError(
            f"Unexpected release coverage: {len(run_rows)} attempts and {len(method_target)} method-target keys"
        )
    if len(repeated) != 5 or {method for method, _ in repeated} != {"TargetDiff"}:
        raise ValueError(f"Unexpected repeat-attempt pattern: {repeated}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_release = repo_root / "data/02_generation_workflows/run_records/retained_2026_runs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=default_release)
    args = parser.parse_args()

    release_root = args.release_root.resolve()
    methods_root = release_root / "methods"
    output_root = release_root / "combined"

    products = (
        ("resource_usage/per_run.tsv", "all_run_attempts.tsv", False),
        ("run_contexts/per_run.tsv", "all_run_contexts.tsv", False),
        ("failure_records/failure_history.tsv", "all_failure_history.tsv", False),
        ("failure_records/current_failures.tsv", "current_failures.tsv", False),
        ("seeds/historical_per_run.tsv", "explicit_seed_records.tsv", True),
    )

    generated: dict[str, list[dict[str, str]]] = {}
    for source_name, output_name, drop_empty in products:
        fields, rows = combine(methods_root, source_name, drop_empty=drop_empty)
        write_tsv(output_root / output_name, fields, rows)
        generated[output_name] = rows

    validate_summary(
        release_root,
        generated["all_run_attempts.tsv"],
        generated["explicit_seed_records.tsv"],
    )
    print(
        "Built retained run indexes: "
        f"{len(generated['all_run_attempts.tsv'])} attempts, "
        f"{len(generated['explicit_seed_records.tsv'])} explicit seed records."
    )


if __name__ == "__main__":
    main()
