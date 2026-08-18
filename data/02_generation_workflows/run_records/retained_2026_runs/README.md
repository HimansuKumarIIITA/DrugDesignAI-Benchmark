# Retained July 2026 generation run metadata

This directory publishes the Git-sized metadata layer of the supplied 12-method
generation run bundle. It records 2,076 attempts over 2,071 unique
method-target pairs and keeps superseded failures rather than collapsing them.

## Availability boundary

The source bundle has two materially different evidence levels:

| Evidence level in the external bundle | Methods | What was supplied |
|---|---|---|
| Full local payload | PFM, MolJO, FlowMol, DrugFlow, TargetDiff | Context records, logs, raw outputs, resource records, failures, and explicit seeds |
| Table/path evidence only | FLOWR, Pocket2Mol, PrexSyn, ReaSyn, REINVENT4_Mol2Mol, ShEPhERD, SynFormer | Target-level usage/status fields and recorded paths; logs/raw outputs were not supplied |

ShEPhERD includes an explicit seed field in its supplied table. The other six
table-only methods do not. `bundle_availability.tsv` describes availability in
the full external bundle, not a claim that raw payloads are tracked in Git.

The external compressed bundle is 6,069,253,541 bytes with SHA-256
`c8a3369dae307ddf0ec6be661e21a4bf55af4dc0b78994f850fa5ef35b89dc82`.
Its payload layer contains 55,078 files and 19,813,371,988 bytes. The bundle is
listed in `doc/external_large_file_manifest.tsv` and is intentionally not
committed to Git.

## Public tables

`combined/` provides analysis-ready cross-method tables:

| File | Rows | Meaning |
|---|---:|---|
| `all_run_attempts.tsv` | 2,076 | Every supplied attempt and resource/status row |
| `all_run_contexts.tsv` | 2,076 | Recorded parameters and explicit seed field where present |
| `all_failure_history.tsv` | 114 | All supplied failed/error/timeout/OOM attempt records |
| `current_failures.tsv` | 109 | Targets whose latest supplied state remains unsuccessful |
| `explicit_seed_records.tsv` | 1,056 | Only source-explicit seeds; no inferred values |

`methods/<method>/` preserves the same records separated by method. The source
filename `seeds/historical_per_run.tsv` means earlier records within the
supplied bundle; it is not evidence that those seeds belong to the paper runs.

`bundle_archive_summary.tsv`, `bundle_availability.tsv`, and
`source_bundle_report.json` are retained source summaries. The combined tables
can be regenerated and validated with:

```bash
python scripts/02_generation_workflows/build_retained_2026_run_indexes.py
```

## Naming and paths

- `REINVENT4_Mol2Mol` is the run-bundle name for the workflow summarized as
  `REINVENT4` in the publication-oriented resource tables.
- `ShEPhERD` is the run-bundle capitalization for the canonical harness ID
  `shepherd`.
- `${SMD_ROOT}` and `${EXTERNAL_SOURCE_ROOT}` are logical provenance tokens,
  not machine-specific absolute paths.
- A blank value means not recorded. It must not be interpreted as zero.

These July 2026 records support current reproducibility. They do not establish
byte identity with the paper's historical native runs, and absent table-only
payloads are not inferred from downstream molecule presence.

