from __future__ import annotations

import csv
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


FIELDS = [
    "timestamp_utc", "gpu_id", "gpu_util_pct", "gpu_memory_mib",
    "gpu_power_w", "gpu_temperature_c", "process_rss_mib", "process_cpu_pct",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _descendants(root_pid: int) -> list[int]:
    found, queue = {root_pid}, [root_pid]
    while queue:
        parent = queue.pop()
        try:
            result = subprocess.run(
                ["pgrep", "-P", str(parent)], capture_output=True, text=True, check=False
            )
        except FileNotFoundError:
            break
        for token in result.stdout.split():
            try:
                pid = int(token)
            except ValueError:
                continue
            if pid not in found:
                found.add(pid)
                queue.append(pid)
    return sorted(found)


def _cpu_sample(pid: int) -> tuple[float, float]:
    pids = _descendants(pid)
    if not pids:
        return 0.0, 0.0
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=,pcpu=", "-p", ",".join(map(str, pids))],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return 0.0, 0.0
    rss_kib = cpu_pct = 0.0
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            rss_kib += float(parts[0])
            cpu_pct += float(parts[1])
    return rss_kib / 1024.0, cpu_pct


def _gpu_sample(gpu_id: int) -> tuple[float | None, ...]:
    try:
        result = subprocess.run([
            "nvidia-smi", "-i", str(gpu_id),
            "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None, None, None, None
    if result.returncode != 0 or not result.stdout.strip():
        return None, None, None, None
    try:
        values = [float(item.strip()) for item in result.stdout.splitlines()[0].split(",")]
        return tuple(values)  # type: ignore[return-value]
    except ValueError:
        return None, None, None, None


class ResourceMonitor(threading.Thread):
    def __init__(self, pid: int, gpu_id: int, interval: float, output: Path):
        super().__init__(daemon=True)
        self.pid = pid
        self.gpu_id = gpu_id
        self.interval = interval
        self.output = output
        self.stop_event = threading.Event()
        self.rows: list[dict[str, object]] = []

    def run(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            while not self.stop_event.is_set():
                gpu_util, gpu_mem, power, temperature = _gpu_sample(self.gpu_id)
                rss, cpu = _cpu_sample(self.pid)
                row = {
                    "timestamp_utc": utc_now(), "gpu_id": self.gpu_id,
                    "gpu_util_pct": gpu_util, "gpu_memory_mib": gpu_mem,
                    "gpu_power_w": power, "gpu_temperature_c": temperature,
                    "process_rss_mib": rss, "process_cpu_pct": cpu,
                }
                self.rows.append(row)
                writer.writerow(row)
                handle.flush()
                self.stop_event.wait(self.interval)

    def stop(self) -> None:
        self.stop_event.set()

    def summary(self, elapsed: float) -> dict[str, object]:
        def values(key: str) -> list[float]:
            return [float(row[key]) for row in self.rows if row.get(key) is not None]

        result: dict[str, object] = {"monitor_samples": len(self.rows)}
        for key in FIELDS[2:]:
            vals = values(key)
            result[f"{key}_mean"] = mean(vals) if vals else ""
            result[f"{key}_max"] = max(vals) if vals else ""
        powers = values("gpu_power_w")
        result["estimated_gpu_energy_wh"] = mean(powers) * elapsed / 3600 if powers else ""
        result["gpu_measurement_scope"] = "whole_device"
        result["cpu_measurement_scope"] = "process_tree"
        return result
