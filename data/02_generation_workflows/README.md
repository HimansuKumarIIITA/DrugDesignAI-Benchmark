# Generation workflow data

This domain separates three kinds of generation evidence that must not be
conflated:

1. `run_records/workflow_target_output_evidence.tsv` is downstream molecule
   presence from the released standardized table. It is partial output
   evidence, not a native execution log.
2. `run_records/retained_2026_runs/` contains normalized metadata from the supplied
   July 2026 run collection: attempts, parameters, explicit seeds, resource
   measurements, and failure states.
3. `current_execution_inputs_2026/` contains the exact prepared inputs supplied
   with those 2026 records, repackaged as a Git-friendly archive.

The July 2026 records comprise 2,076 attempts over 2,071 unique method-target
pairs. Five TargetDiff targets have a failed attempt followed by a successful
rerun. The existing resource-analysis table therefore has 2,071 latest
method-target rows, whereas the retained attempt table has 2,076 rows.

The large companion run bundle remains external. It contains complete supplied
logs and raw outputs for PFM, MolJO, FlowMol, DrugFlow, and TargetDiff. For the
other seven methods, the source bundle contains only target-level usage/status
tables and recorded path references; missing payloads were not reconstructed.

These 2026 materials improve present-day traceability but are not asserted to
be byte-identical paper-run artifacts. The paper used workflow-specific seeds;
the repository harness default of 2026 must not be assigned retroactively to
the paper runs.

