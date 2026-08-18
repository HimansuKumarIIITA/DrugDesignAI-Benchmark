# Data dictionary

## Target index

`data/01_benchmark_dataset/metadata/target_index.tsv` contains one row per benchmark target.

| Field | Meaning |
|---|---|
| `target_id` | Stable benchmark target identifier |
| `cohort` | AlignDockBench, PoseBusters, or PLINDER |
| `source_target_id` | Identifier used by the source cohort |
| `pdb_id` | PDB identifier parsed from the source ID |
| `archive_name` | Cohort release archive containing the target |
| `target_asset_directory` | Repository-relative local asset directory |
| `protein_pdb_path` | Prepared/canonical protein PDB supplied in the legacy release |
| `reference_ligand_path` | Target-level `ligand.sdf` |
| `pocket_asset_path` | Existing cohort-specific pocket asset, currently `cavity.as` for ADB only |
| `explicit_generation_pocket_pdb_path` | Canonical target-index pocket PDB path; blank because the July 2026 run-specific pockets are indexed separately and are not relabeled as historical target assets |
| `metadata_path` | Primary target metadata JSON |
| `additional_metadata_paths` | Additional source/entry/system metadata |
| `target_file_count` | Number of files beneath the target directory |
| `in_current_standardized_molecule_release` | Whether the target occurs in the current 97-target molecule release |
| `current_release_workflow_count` | Number of represented workflows for that target |
| `special_case` | Explicit special handling note, including 5OHE |

## Workflow-target output evidence

`data/02_generation_workflows/run_records/workflow_target_output_evidence.tsv` is deliberately partial.

`standardized_molecule_rows` is a downstream count, not a native raw-output count. Empty runtime, VRAM, raw-count, and failure fields mean that corresponding source records have not been supplied. `partial_output_evidence_only` must not be converted to `complete` without native run context and logs.

## July 2026 generation inputs and run records

`data/02_generation_workflows/current_execution_inputs_2026/manifest_portable.csv`
contains 175 runnable targets and archive-relative prepared protein, ligand,
raw-pocket, and normalized-pocket paths. The accompanying failure table records
the 5OHE dative-bond exception. These are current-execution inputs, not claimed
paper-run inputs.

`data/02_generation_workflows/run_records/retained_2026_runs/combined/`
contains 2,076 attempt rows over 2,071 unique method-target keys, 2,076 context
rows, 114 historical failure rows, 109 current failures, and 1,056 explicit
seed rows. See the domain-specific data dictionary in that directory for field
semantics and evidence boundaries.

## Standardized molecule table

The combined gzip CSV contains:

| Field | Meaning |
|---|---|
| `tool` | Reported workflow name in the legacy analysis |
| `target_id` | Benchmark target identifier |
| `molecule_id` | Stable molecule identifier in the current release |
| `canonical_smiles` | Canonical SMILES emitted by the legacy harmonization process |
| `source_row` | Row number in an external legacy result table |
| `source_file` | Logical `external_provenance/...` locator for an omitted legacy source; not an operational dependency |

Per-workflow `.smi.gz` files contain tab-separated canonical SMILES, molecule ID, and target ID without a header.


## BRAF SAFC records

The labeled ligand table contains `inchikey`, `smiles_canon`, `pActivity`,
`n_measurements`, binary `label`, and `source`. The saved models consume the
source-provided `label` column directly. `pActivity` is retained as assay
metadata and is not used here to reconstruct a BRAF class threshold.

`receptor_selection_manifest.csv` contains 600 candidates. `selected` and
`selection_rank` identify the 50-member pooled ensemble;
`repository_pdb_path` and `repository_pdbqt_path` are populated only for
the 50 included structures. `selected_receptors_with_boxes.csv` provides one
portable row per included receptor and its per-receptor docking centre.

`molecule_index_crosswalk.tsv` connects `braf_molecule_uid` to the main
`standardized_molecule_id` by exact workflow and canonical SMILES. It contains
1,116 exact matches and one explicit `unmatched_after_standardization` row.

The combined BRAF score table contains input identifiers and molecular
annotations plus `safc_mean_vina_score`, `safc_extra_trees_score`,
`safc_extra_trees_std`, global/workflow ranks, binary threshold status,
observed/expected conformation counts, and `safc_status`. All 1,117 rows
have status `ok` and 50/50 conformation coverage.

## Generation resource summaries

`result/02_generation_workflows/resource_usage/target_level_resource_summary.csv`
contains one row per retained workflow-target resource record. Runtime columns
refer to a target or run attempt when available. CPU RSS/utilization are
process-level measurements; GPU memory/utilization, power, energy, and
temperature are device-telemetry summaries. Missing values mean not monitored
or not recoverable, not zero.

This 2,071-row latest method-target table is linked by method/target to the
2,076-row July 2026 attempt table. The five-row difference consists of retained
failed TargetDiff attempts followed by successful reruns. The resource summary
uses `REINVENT4`; the run bundle uses the more specific alias
`REINVENT4_Mol2Mol`.

## Docking and multi-objective records

The normalized docking table contains QED, raw and normalized SA, Vina score,
validity/complete-case flags, supplied threshold-pass flags, target Vina median
and MAD, robust/favorable z-scores, and molecule linkage metadata. The Pareto
result adds `pareto_optimal`.

| Field | Meaning |
|---|---|
| `molecule_id` | Current canonical ID where an exact link exists; otherwise the retained historical ID |
| `molecule_id_original` | Identifier supplied in the retained docking result |
| `molecule_id_link_status` | Exact linkage or explicit non-forced ambiguity/mismatch state |
| `source_file` | Logical `external_provenance/...` locator, not a machine path |
| `complete_case` | QED, SA, and Vina values are all available |
| `qed_pass` | Supplied QED >= 0.7 flag |
| `sa_pass` | Supplied normalized SA >= 0.667 flag |
| `vina_pass` | Supplied Vina <= -7 kcal/mol flag |
| `pareto_optimal` | Supplied Pareto membership within the retained analysis |

## ADMET records

The validity cohort retains both valid and invalid source rows. `rdkit_valid`
is the supplied authoritative historical annotation; it was not regenerated.
The unique-SMILES ADME table contains 17 resolved ADMET-AI endpoints plus
`prediction_origin` (`reused_existing` or `incremental`). The molecule-level
ADME result adds Lipinski descriptors, endpoint aliases, domain flags,
`adme_domain_score_pct`, and `adme_soft_pass`.

The toxicity cohort contains prediction burden and mechanistic-class fields.
`molecule_id_link_status` distinguishes existing canonical IDs, exact links
added during integration, historical IDs absent from the current index,
source-row/SMILES disagreement, and records with no exact current-index match.
These are predicted liabilities, not experimental labels.
