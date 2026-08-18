from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / "workflow"
sys.path.insert(0, str(WORKFLOW))

import vina_backend


def test_cpu_vina_command_keeps_rectangular_box_and_seed(monkeypatch):
    monkeypatch.setenv("WORKFLOW_DOCKING_BACKEND", "vina")
    command = vina_backend.build_single_ligand_command(
        "vina",
        Path("ligand.pdbqt"),
        Path("receptor.pdbqt"),
        Path("pose.pdbqt"),
        Path("vina.log"),
        1.0,
        2.0,
        3.0,
        22.0,
        28.0,
        22.0,
        8,
        3,
        42,
    )
    values = dict(zip(command[1::2], command[2::2]))
    assert float(values["--size_x"]) == pytest.approx(22.0)
    assert float(values["--size_y"]) == pytest.approx(28.0)
    assert float(values["--size_z"]) == pytest.approx(22.0)
    assert int(values["--seed"]) == 42


def test_canonical_state_map_is_braf_three_state_ensemble():
    yaml = pytest.importorskip("yaml")
    state_map = yaml.safe_load((ROOT / "configs" / "state_map.yaml").read_text())
    assert state_map["case"]["benchmark_system"] == "BRAF/3SKC"
    assert state_map["case"]["receptor_ensemble"] == ["2FB8", "1UWH", "3SKC"]
    assert set(state_map["states"]) == {
        "BRAF_Type1_2FB8",
        "BRAF_Type2_1UWH",
        "BRAF_Type12_3SKC",
    }
    assert state_map["state_selection"]["pooled_across_states"] is True
    assert state_map["state_selection"]["rmsd_dedup_angstrom"] == pytest.approx(0.9)
    assert state_map["state_selection"]["max_total_full"] == 50
