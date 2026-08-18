#!/usr/bin/env python3

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "config.yaml"
with open(CFG_PATH) as handle:
    CFG = yaml.safe_load(handle)


def docking_backend() -> str:
    backend = str(
        os.environ.get(
            "WORKFLOW_DOCKING_BACKEND",
            CFG.get("docking", {}).get("backend", "vina"),
        )
    ).strip().lower()
    if backend not in {"vina", "vina_gpu"}:
        raise ValueError(f"Unsupported docking.backend: {backend}")
    return backend


def _resolve_candidate(candidate: str | None) -> str | None:
    if not candidate:
        return None
    resolved = shutil.which(candidate) if Path(candidate).name == candidate else candidate
    if resolved and Path(resolved).exists():
        return str(resolved)
    return None


def resolve_vina_executable() -> str:
    if docking_backend() == "vina_gpu":
        configured = CFG.get("executables", {}).get(
            "vina_gpu",
            "tools/Vina-GPU-2.1/AutoDock-Vina-GPU-2.1/AutoDock-Vina-GPU-2-1",
        )
        for candidate in [
            os.environ.get("WORKFLOW_VINA_GPU"),
            os.environ.get("VINA_GPU"),
            str(ROOT / configured) if not Path(configured).is_absolute() else configured,
            configured,
        ]:
            resolved = _resolve_candidate(candidate)
            if resolved:
                return resolved
        raise FileNotFoundError(
            "Vina-GPU 2.1 executable not found. Set WORKFLOW_VINA_GPU or configure executables.vina_gpu."
        )

    configured = CFG.get("executables", {}).get("vina", "vina")
    for candidate in [os.environ.get("WORKFLOW_VINA"), os.environ.get("VINA"), configured, "vina"]:
        resolved = _resolve_candidate(candidate)
        if resolved:
            return resolved
    raise FileNotFoundError("AutoDock Vina executable not found. Set WORKFLOW_VINA or install vina.")


def vina_runtime_cwd(executable: str) -> str | None:
    if docking_backend() != "vina_gpu":
        return None
    return str(Path(executable).resolve().parent)


def vina_gpu_options() -> dict:
    options = CFG.get("docking", {}).get("vina_gpu", {}) or {}
    opencl_binary_path = os.environ.get(
        "WORKFLOW_VINA_GPU_OPENCL_PATH",
        options.get(
            "opencl_binary_path",
            "tools/Vina-GPU-2.1/AutoDock-Vina-GPU-2.1",
        ),
    )
    opencl_binary_path = Path(opencl_binary_path)
    if not opencl_binary_path.is_absolute():
        opencl_binary_path = ROOT / opencl_binary_path
    return {
        "thread": int(options.get("thread", 8000)),
        "search_depth": int(options["search_depth"]) if options.get("search_depth") is not None else None,
        "rilc_bfgs": int(options.get("rilc_bfgs", 1)),
        "opencl_binary_path": str(opencl_binary_path),
    }


def parse_score_from_output_text(output_text: str) -> float | None:
    for line in output_text.splitlines():
        match = re.match(r"\s+1\s+([-\d.]+)", line)
        if match:
            return float(match.group(1))
    return None


def parse_score_from_pose_file(pose_file: Path) -> float | None:
    if not pose_file.exists():
        return None
    with open(pose_file) as handle:
        for line in handle:
            if line.startswith("REMARK VINA RESULT:"):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        return float(parts[3])
                    except ValueError:
                        return None
    return None


def build_single_ligand_command(
    executable: str,
    ligand_pdbqt: Path,
    receptor_pdbqt: Path,
    out_file: Path,
    log_file: Path,
    center_x: float,
    center_y: float,
    center_z: float,
    size_x: float,
    size_y: float,
    size_z: float,
    exhaustiveness: int,
    num_modes: int,
    seed: int,
) -> list[str]:
    backend = docking_backend()
    if backend == "vina_gpu":
        gpu_cfg = vina_gpu_options()
        cmd = [
            executable,
            "--receptor", str(receptor_pdbqt),
            "--ligand", str(ligand_pdbqt),
            "--out", str(out_file),
            "--log", str(log_file),
            "--center_x", f"{center_x:.3f}",
            "--center_y", f"{center_y:.3f}",
            "--center_z", f"{center_z:.3f}",
            "--size_x", str(size_x),
            "--size_y", str(size_y),
            "--size_z", str(size_z),
            "--thread", str(gpu_cfg["thread"]),
            "--opencl_binary_path", gpu_cfg["opencl_binary_path"],
            "--rilc_bfgs", str(gpu_cfg["rilc_bfgs"]),
            "--num_modes", str(num_modes),
        ]
        if gpu_cfg["search_depth"] is not None:
            cmd.extend(["--search_depth", str(gpu_cfg["search_depth"])])
        return cmd

    return [
        executable,
        "--receptor", str(receptor_pdbqt),
        "--ligand", str(ligand_pdbqt),
        "--center_x", f"{center_x:.3f}",
        "--center_y", f"{center_y:.3f}",
        "--center_z", f"{center_z:.3f}",
        "--size_x", str(size_x),
        "--size_y", str(size_y),
        "--size_z", str(size_z),
        "--out", str(out_file),
        "--exhaustiveness", str(exhaustiveness),
        "--num_modes", str(num_modes),
        "--cpu", "1",
        "--seed", str(seed),
    ]
