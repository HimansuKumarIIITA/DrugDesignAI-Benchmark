# Retained run metadata dictionary

## `combined/all_run_attempts.tsv`

| Field | Meaning |
|---|---|
| `run_id` | Stable archive-local attempt identifier |
| `method` | Run-bundle method name |
| `source_kind` | `local_cost` for the five local payload sets; `external_usage` for supplied usage/status tables |
| `source_row` | One-based row in the normalized source table |
| `target_index` | Source target index when recorded |
| `target_id` | Benchmark target identifier |
| `start_utc`, `end_utc` | Supplied UTC timestamps; blank when unavailable |
| `num_samples` | Requested sample count when recorded |
| `seed` | Explicit source seed only; never inferred |
| `status`, `exit_code` | Supplied normalized terminal state and exit code |
| `elapsed_sec` | Supplied wall-clock duration |
| `gpu_id` | Recorded GPU device identifier |
| `vram_max_mib`, `vram_mean_mib` | Device GPU-memory measurements |
| `gpu_util_max_pct`, `gpu_util_mean_pct` | Device utilization measurements |
| `cpu_rss_max_mib`, `cpu_rss_mean_mib` | Process-tree resident CPU memory; source KiB values were converted to MiB where applicable |
| `cpu_percent_max`, `cpu_percent_mean` | Supplied process CPU percentages; values may exceed 100% for multi-core use |
| `monitor_samples` | Number of telemetry samples where recorded |
| `log_path_recorded`, `output_path_recorded` | Logical record of the source path; existence is governed by `bundle_availability.tsv` |

Resource records are descriptive measurements collected under heterogeneous
workflow environments. They are not a controlled hardware-normalized speed
comparison. Blank telemetry fields mean not measured or not supplied.

## Context, failure, and seed tables

- `all_run_contexts.tsv` records `parameters_json` and its `context_origin`.
  `recorded_table` is a normalized table record, not necessarily a complete
  native command/config file.
- `all_failure_history.tsv` retains all 114 supplied failure records. Five
  TargetDiff failures were followed by successful reruns.
- `current_failures.tsv` retains only the 109 latest unresolved target states.
- `explicit_seed_records.tsv` contains 1,056 nonblank source seeds: 880 local
  attempt records and 176 ShEPhERD table records.

The five local methods used per-target explicit seeds beginning at 2024; this
release preserves the values row by row. The repository-wide default seed 2026
is only a future-run default, and neither value is retroactively assigned to
paper runs.

