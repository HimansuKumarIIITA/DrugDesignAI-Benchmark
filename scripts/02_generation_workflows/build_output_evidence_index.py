#!/usr/bin/env python3
"""Build partial workflow-target evidence from standardized molecule records.

This deliberately does not infer raw completion, technical success, runtime, or
VRAM. Those fields require native run records and logs that are not in the
current release inputs.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    REPO_ROOT
    / "data/03_smiles_standardization_and_measurements/standardized_molecules"
    / "combined/all_12_models_generated_molecules.csv.gz"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data/02_generation_workflows/run_records"
    / "workflow_target_output_evidence.tsv"
)

WORKFLOW_IDS = {
    "TargetDiff": "targetdiff",
    "Pocket2Mol": "pocket2mol",
    "FlowMol": "flowmol",
    "DrugFlow": "drugflow",
    "PFM": "pfm",
    "ShEPhERD": "shepherd",
    "FLOWR": "flowr",
    "SynFormer": "synformer",
    "ReaSyn": "reasyn",
    "REINVENT4": "reinvent4_mol2mol",
    "PrexSyn": "prexsyn",
    "MolJO": "moljo",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--requested-count", type=int, default=100)
    parser.add_argument("--near-complete-threshold", type=int, default=90)
    args = parser.parse_args()

    counts: Counter[tuple[str, str]] = Counter()
    with gzip.open(args.input, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            counts[(row["tool"], row["target_id"])] += 1

    rows = []
    for (reported_name, target_id), standardized_rows in sorted(counts.items()):
        workflow_id = WORKFLOW_IDS[reported_name]
        rows.append({
            "evidence_run_id": (
                f"{workflow_id}__{target_id}__legacy_standardized_output"
            ),
            "workflow_id": workflow_id,
            "reported_workflow_name": reported_name,
            "target_id": target_id,
            "run_record_status": "partial_output_evidence_only",
            "requested_output_count_from_legacy_config": args.requested_count,
            "raw_output_count": "",
            "standardized_molecule_rows": standardized_rows,
            "meets_legacy_near_complete_threshold": (
                "true"
                if standardized_rows >= args.near_complete_threshold
                else "false"
            ),
            "runtime_seconds": "",
            "observed_peak_vram_mb": "",
            "failure_stage": "",
            "failure_reason": "",
            "evidence_source": args.input.relative_to(REPO_ROOT).as_posix(),
            "limitations": (
                "Presence of standardized molecules proves downstream output "
                "evidence only; it does not establish native raw-output count, "
                "zero-exit completion, runtime, VRAM, or a unique invocation."
            ),
        })

    expected = 12 * 97
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} workflow-target pairs; got {len(rows)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}: {len(rows)} partial evidence rows")


if __name__ == "__main__":
    main()
