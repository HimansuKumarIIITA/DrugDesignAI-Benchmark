#!/usr/bin/env python3
"""Run-local wrapper for one-off molecule prediction with the current training run."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import yaml


RUN_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = RUN_ROOT.parent.parent
WORKSPACE_SCRIPTS = WORKSPACE_ROOT / "scripts"

if str(WORKSPACE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_SCRIPTS))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def patch_vina_backend(run_cfg: dict) -> None:
    vina_backend = sys.modules["vina_backend"]
    vina_backend.ROOT = RUN_ROOT
    vina_backend.CFG_PATH = RUN_ROOT / "configs" / "config.yaml"
    vina_backend.CFG = run_cfg


def patch_dock09(dock09, run_cfg: dict, state_map: dict) -> None:
    paths = run_cfg.get("paths", {})
    dock09.ROOT = RUN_ROOT
    dock09.CFG_PATH = RUN_ROOT / "configs" / "config.yaml"
    dock09.STATE_MAP = RUN_ROOT / "configs" / "state_map.yaml"
    dock09.SELECTED_MANIFEST = RUN_ROOT / "graphs" / "manifests" / "selected_receptors.csv"
    dock09.CFG = run_cfg
    dock09.SM = state_map
    dock09.STATE_CFGS = state_map["states"]
    dock09.PATHS = paths
    dock09.EXHAUSTIVENESS = run_cfg["docking"]["exhaustiveness"]
    dock09.NUM_MODES = run_cfg["docking"]["num_modes"]
    dock09.BOX_FILE = RUN_ROOT / "docking" / "box_center.txt"
    dock09.LIG_DIR = RUN_ROOT / paths.get("ligand_pdbqt_dir", "docking/ligands")
    dock09.RESULT_DIR = RUN_ROOT / "docking" / "results"
    dock09.LOG_DIR = RUN_ROOT / "logs" / "vina_snap"
    dock09.POCKET_RESIDS = state_map.get("pocket_resids", [])
    if hasattr(dock09, "_load_template_atom_keys"):
        dock09._load_template_atom_keys.cache_clear()


def patch_graph10(graph10, run_cfg: dict, state_map: dict) -> None:
    paths = run_cfg.get("paths", {})
    graph10.ROOT = RUN_ROOT
    graph10.CFG_PATH = RUN_ROOT / "configs" / "config.yaml"
    graph10.STATE_MAP = RUN_ROOT / "configs" / "state_map.yaml"
    graph10.GRAPH_DIR = RUN_ROOT / "graphs" / "graph_inputs"
    graph10.MANIFEST_DIR = RUN_ROOT / "graphs" / "manifests"
    graph10.BOX_FILE = RUN_ROOT / "docking" / "box_center.txt"
    graph10.CFG = run_cfg
    graph10.SM = state_map
    graph10.PATHS = paths
    graph10.INTERNAL_CSV = RUN_ROOT / paths.get("ligand_internal_csv", "data/processed/ligand_internal.csv")
    graph10.LEGACY_INTERNAL_CSV = RUN_ROOT / paths.get("legacy_internal_csv", "data/processed/zak_internal.csv")
    graph10.EXTERNAL_CSV = RUN_ROOT / paths.get("bindingdb_external_csv", "data/external/bindingdb_external.csv")
    graph10.PRIMARY_DISTANCE = state_map.get("state_metrics", {}).get("primary_distance", {})
    graph10.SECONDARY_LOOP = state_map.get("state_metrics", {}).get("secondary_loop", {})
    graph10.POCKET_RESIDS = [int(resid) for resid in state_map.get("pocket_resids", [])]
    graph10.BOX_CENTER = graph10._read_box_center()


def patch_pred14(pred14, local_train11) -> None:
    pred14.ROOT = RUN_ROOT
    model_dir_override = os.environ.get("WORKFLOW_MODEL_DIR")
    if model_dir_override:
        model_dir = Path(model_dir_override)
        if not model_dir.is_absolute():
            model_dir = RUN_ROOT / model_dir
    else:
        model_dir = RUN_ROOT / "models" / "equiscore_tl_imb_resample_focal_r15_retry"
    pred14.MODEL_DIR = model_dir
    pred14.CHECKPOINT_DIR = pred14.MODEL_DIR / "checkpoints"
    pred14.GRAPH_MANIFEST = RUN_ROOT / "graphs" / "manifests" / "graph_manifest.csv"
    pred14.COMPLEX_MANIFEST = RUN_ROOT / "docking" / "results" / "complex_manifest.csv"
    pred14.DEFAULT_OUTPUT_DIR = RUN_ROOT / "analysis" / "oneoff_predictions"
    pred14.train11 = local_train11


def main() -> None:
    with open(RUN_ROOT / "configs" / "config.yaml") as handle:
        run_cfg = yaml.safe_load(handle)
    with open(RUN_ROOT / "configs" / "state_map.yaml") as handle:
        state_map = yaml.safe_load(handle)

    backend_override = os.environ.get("WORKFLOW_DOCKING_BACKEND")
    if backend_override:
        run_cfg.setdefault("docking", {})["backend"] = backend_override.strip()

    pred14 = load_module("runlocal_pred14", WORKSPACE_SCRIPTS / "14_predict_molecules.py")
    local_train11 = load_module("runlocal_train11", RUN_ROOT / "scripts" / "11_train_equiscore_tl.py")

    patch_vina_backend(run_cfg)
    patch_dock09(pred14.dock09, run_cfg, state_map)
    patch_graph10(pred14.graph10, run_cfg, state_map)
    patch_pred14(pred14, local_train11)

    pred14.main()


if __name__ == "__main__":
    main()