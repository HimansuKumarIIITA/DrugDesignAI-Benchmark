# Retained generation resource summaries

This directory contains the supplied runtime and resource-usage summaries for
the 12 generation workflows over the 176-target benchmark. These are retained
measurement summaries, not a controlled hardware-normalized speed comparison.

The corresponding July 2026 attempt-level evidence is published under
`data/02_generation_workflows/run_records/retained_2026_runs/`. It has 2,076
rows because five failed TargetDiff attempts are preserved before their
successful reruns; this directory summarizes the 2,071 unique method-target
keys. `REINVENT4` here maps to `REINVENT4_Mol2Mol` in the run bundle.

## Files and measurement scope

- `target_level_resource_summary.csv`: 2,071 workflow-target resource records.
  Wall-time fields are target/run-attempt measurements when present; CPU RSS is
  process-level; GPU memory, utilization, power, energy, and temperature are
  device telemetry summarized over the associated target interval.
- `model_level_robustness_resource_summary.csv`: workflow-level robustness,
  completion-evidence, validity, and median resource summaries.
- `resource_coverage_quality_control.csv`: field coverage for each workflow.
- `resource_consumption_numeric.csv`: retained numeric publication summary.
- `resource_consumption_coverage.csv`: explicit numerator/denominator coverage.
- `resource_consumption_publication.csv`: formatted retained supplementary table.

Blank values mean that a metric was not monitored or was not recoverable for
that workflow. `resource_log_available` does not imply that every original raw
log is included here. Completion and molecule-yield fields combine retained
output evidence with resource records and must not be re-described as a full
native execution log.

The generic summarizer is
[`scripts/02_generation_workflows/make_resource_consumption_summary.py`](../../../scripts/02_generation_workflows/make_resource_consumption_summary.py).
