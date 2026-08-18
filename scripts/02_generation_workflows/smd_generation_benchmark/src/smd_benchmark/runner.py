from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from pathlib import Path

from .adapters import RunContext, command, prepare, safe_target_id
from .config import method_config
from .manifest import Target
from .resources import ResourceMonitor, utc_now


SUMMARY_FIELDS = [
    "method", "index", "target_id", "status", "return_code", "num_samples", "seed",
    "gpu_id", "start_utc", "end_utc", "elapsed_sec", "command_json", "cwd",
    "log_path", "output_dir", "telemetry_path", "artifact_count", "output_bytes", "monitor_samples",
    "gpu_util_pct_mean", "gpu_util_pct_max", "gpu_memory_mib_mean", "gpu_memory_mib_max",
    "gpu_power_w_mean", "gpu_power_w_max", "gpu_temperature_c_mean", "gpu_temperature_c_max",
    "process_rss_mib_mean", "process_rss_mib_max", "process_cpu_pct_mean", "process_cpu_pct_max",
    "estimated_gpu_energy_wh", "gpu_measurement_scope", "cpu_measurement_scope",
]


ARTIFACT_PATTERNS = {
    "pfm": ("result_*.pt",),
    "moljo": ("generated_mol/**/*", "test_outputs/**/*"),
    "flowmol": ("samples.sdf",),
    "drugflow": ("samples.sdf",),
    "targetdiff": ("**/*.pt", "**/*.sdf"),
    "flowr": ("**/*.sdf",),
    "pocket2mol": ("samples/**/*.sdf",),
    "prexsyn": ("samples.pkl",),
    "reasyn": ("samples.csv",),
    "reinvent4_mol2mol": ("samples.csv",),
    "shepherd": ("samples.pkl", "generated.sdf"),
    "synformer": ("samples.csv",),
}


def artifacts(method: str, output_dir: Path) -> list[Path]:
    found: set[Path] = set()
    for pattern in ARTIFACT_PATTERNS[method]:
        found.update(path for path in output_dir.glob(pattern) if path.is_file() and path.stat().st_size)
    return sorted(found)


def append_summary(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def run_target(
    project_root: Path, config: dict, method: str, target: Target, output_root: Path,
    num_samples: int, seed: int, gpu_id: int, interval: float, dry_run: bool,
) -> dict[str, object]:
    output_dir = output_root / method / safe_target_id(target.target_id)
    ctx = RunContext(method, target, output_dir, num_samples, seed, gpu_id,
                     method_config(config, method), project_root, dry_run)
    prepare(ctx)
    cmd, cwd, extra_env = command(ctx)
    log_path = output_dir / "run.log"
    telemetry = output_dir / "resource_samples.csv"
    context = {
        "method": method, "target_id": target.target_id, "index": target.index,
        "num_samples": num_samples, "seed": seed, "gpu_id": gpu_id,
        "command": cmd, "cwd": str(cwd),
        "inputs": {"protein": str(target.protein_path or ""), "ligand": str(target.ligand_path or ""),
                   "pocket": str(target.pocket_path or ""), "has_reference_smiles": bool(target.reference_smiles)},
    }
    (output_dir / "run_context.json").write_text(json.dumps(context, indent=2) + "\n", encoding="utf-8")
    if dry_run:
        print(json.dumps(context, indent=2))
        return {"method": method, "target_id": target.target_id, "status": "dry_run"}

    done = output_dir / ".complete"
    if done.exists():
        return {"method": method, "target_id": target.target_id, "status": "skipped"}
    env = os.environ.copy()
    env.update(extra_env)
    start_utc, start = utc_now(), time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        monitor = ResourceMonitor(process.pid, gpu_id, interval, telemetry)
        monitor.start()
        return_code = process.wait()
        elapsed = time.perf_counter() - start
        monitor.stop()
        monitor.join(timeout=max(30.0, interval * 2))
    output_artifacts = artifacts(method, output_dir)
    if return_code != 0:
        status = "failed"
    elif not output_artifacts:
        status = "failed_missing_artifact"
    else:
        status = "success"
    if status == "success":
        done.write_text(utc_now() + "\n", encoding="utf-8")
    row: dict[str, object] = {
        "method": method, "index": target.index, "target_id": target.target_id,
        "status": status, "return_code": return_code, "num_samples": num_samples,
        "seed": seed, "gpu_id": gpu_id, "start_utc": start_utc, "end_utc": utc_now(),
        "elapsed_sec": elapsed, "command_json": json.dumps(cmd), "cwd": str(cwd),
        "log_path": str(log_path), "output_dir": str(output_dir), "telemetry_path": str(telemetry),
        "artifact_count": len(output_artifacts),
        "output_bytes": sum(path.stat().st_size for path in output_artifacts),
        **monitor.summary(elapsed),
    }
    append_summary(output_root / method / "resource_summary.csv", row)
    return row
