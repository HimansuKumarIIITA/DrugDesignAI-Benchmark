#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


METHODS = (
    "pfm", "moljo", "flowmol", "drugflow", "targetdiff", "flowr",
    "pocket2mol", "prexsyn", "reasyn", "reinvent4_mol2mol", "shepherd", "synformer",
)


def number(row: dict[str, str], key: str) -> float | None:
    try:
        return float(row[key]) if row.get(key, "") != "" else None
    except ValueError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Create one paper-oriented resource row per method")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summaries = []
    for method in METHODS:
        path = args.output_root.expanduser().resolve() / method / "resource_summary.csv"
        rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.is_file() else []
        elapsed = [value for row in rows if (value := number(row, "elapsed_sec")) is not None]
        energy = [value for row in rows if (value := number(row, "estimated_gpu_energy_wh")) is not None]
        memory = [value for row in rows if (value := number(row, "gpu_memory_mib_max")) is not None]
        rss = [value for row in rows if (value := number(row, "process_rss_mib_max")) is not None]
        util_weighted_numerator = util_weighted_denominator = 0.0
        for row in rows:
            util, wall = number(row, "gpu_util_pct_mean"), number(row, "elapsed_sec")
            if util is not None and wall is not None:
                util_weighted_numerator += util * wall
                util_weighted_denominator += wall
        summaries.append({
            "method": method, "recorded_targets": len(rows),
            "successful_targets": sum(row.get("status") == "success" for row in rows),
            "failed_targets": sum(str(row.get("status", "")).startswith("failed") for row in rows),
            "total_gpu_hours": sum(elapsed) / 3600 if elapsed else "",
            "mean_minutes_per_target": statistics.mean(elapsed) / 60 if elapsed else "",
            "median_minutes_per_target": statistics.median(elapsed) / 60 if elapsed else "",
            "max_gpu_memory_gib": max(memory) / 1024 if memory else "",
            "time_weighted_gpu_util_pct": util_weighted_numerator / util_weighted_denominator if util_weighted_denominator else "",
            "max_process_rss_gib": max(rss) / 1024 if rss else "",
            "estimated_gpu_energy_kwh": sum(energy) / 1000 if energy else "",
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(args.output)


if __name__ == "__main__":
    main()

