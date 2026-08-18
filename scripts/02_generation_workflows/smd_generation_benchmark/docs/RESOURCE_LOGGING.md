# Resource Logging

The harness samples every running target at `benchmark.monitor_interval_sec` (default 5 seconds).

| Field family | Scope | Source |
|---|---|---|
| GPU utilization, memory, power, temperature | whole selected GPU | `nvidia-smi` |
| CPU percentage and resident memory | launched process and descendants | `ps` / `pgrep` |
| wall time | one target invocation | monotonic clock |
| estimated GPU energy | mean sampled board power x wall time | derived |

The GPU figures include other processes on the same device. For publication runs, allocate the GPU exclusively and report the sampling interval. `resource_samples.csv` is target-specific and never shared across methods; `resource_summary.csv` is method-specific and append-only.

The monitor is observational. Failure to query `nvidia-smi` leaves GPU fields empty rather than failing molecule generation.

`scripts/summarize_resources.py` produces one row per method with coverage, total GPU hours, per-target time, peak GPU/CPU memory, time-weighted GPU utilization, and estimated energy. Keep `recorded_targets` and `successful_targets` in the paper table so averages from 175 and 176 targets cannot be mistaken for the same denominator.
