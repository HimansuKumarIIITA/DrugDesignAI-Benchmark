#!/usr/bin/env python3
"""Wait for docking schedulers, repair missing poses, and finish prediction."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
PREDICT_SCRIPT = Path(__file__).with_name("15_predict_generated_extra_trees.py")
DEFAULT_OUTPUT = REPO_ROOT / "result/06_safc/braf_safc_scores/runtime"


def process_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    try:
        return stat_path.read_text().split()[2] != "Z"
    except (OSError, IndexError):
        return False


def valid_pose_count(output_dir: Path) -> int:
    count = 0
    for path in (output_dir / "docking" / "poses").rglob("*.pdbqt"):
        try:
            if "REMARK VINA RESULT:" in path.read_text(errors="ignore"):
                count += 1
        except OSError:
            pass
    return count


def run_phase(arguments: list[str], env: dict[str, str]) -> None:
    command = [sys.executable, str(PREDICT_SCRIPT), *arguments]
    print(f"[finalizer] running: {' '.join(command)}", flush=True)
    subprocess.run(command, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--wait-pids", type=int, nargs="*", default=[])
    parser.add_argument("--retry-rounds", type=int, default=3)
    parser.add_argument("--dock-workers", type=int, default=200)
    args = parser.parse_args()

    env = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = "1"

    while True:
        active = [pid for pid in args.wait_pids if process_alive(pid)]
        if not active:
            break
        print(f"[finalizer] waiting for docking schedulers: {active}", flush=True)
        time.sleep(300)

    molecules = sum(1 for _ in open(args.output_dir / "input_manifest.csv")) - 1
    receptors = sum(1 for _ in open(args.output_dir / "selected_receptors_with_boxes.csv")) - 1
    expected = molecules * receptors
    previous = valid_pose_count(args.output_dir)
    print(f"[finalizer] first pass poses: {previous:,}/{expected:,}", flush=True)

    for retry_round in range(1, args.retry_rounds + 1):
        if previous >= expected:
            break
        run_phase([
            "--phase", "dock",
            "--output-dir", str(args.output_dir),
            "--dock-workers", str(args.dock_workers),
            "--shards-per-receptor", "4",
            "--retry-failed",
        ], env)
        current = valid_pose_count(args.output_dir)
        print(f"[finalizer] retry {retry_round}: {current:,}/{expected:,} poses", flush=True)
        if current == previous:
            break
        previous = current

    run_phase([
        "--phase", "features",
        "--output-dir", str(args.output_dir),
        "--feature-workers", "50",
        "--rebuild-features",
    ], env)
    run_phase(["--phase", "predict", "--output-dir", str(args.output_dir)], env)

    completion = {
        "status": "complete",
        "molecules": molecules,
        "receptors": receptors,
        "expected_poses": expected,
        "valid_poses": valid_pose_count(args.output_dir),
        "completed_at_epoch": time.time(),
        "combined_predictions": str(
            args.output_dir / "results" /
            "All_12_Tools_ADB_3skc_BR2_A_801_QED_SA_Vina_SAFC_ExtraTrees.csv"
        ),
    }
    (args.output_dir / "completion.json").write_text(json.dumps(completion, indent=2) + "\n")
    print(json.dumps(completion, indent=2), flush=True)


if __name__ == "__main__":
    main()
