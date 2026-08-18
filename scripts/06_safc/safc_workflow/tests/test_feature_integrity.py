from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


features = load_module(
    "safc_feature_integrity",
    ROOT / "workflow" / "build_complex_features.py",
)


def nonempty(path: Path, text: str = "x\n") -> Path:
    path.write_text(text)
    return path


def manifest_frame(root: Path) -> pd.DataFrame:
    shared = nonempty(root / "structure.dat")
    rows = []
    for ligand in ["L1", "L2"]:
        for state, receptor in [("state_a", "rec_a"), ("state_b", "rec_b")]:
            rows.append(
                {
                    "inchikey": ligand,
                    "receptor": receptor,
                    "state_arm": state,
                    "vina_score": -7.0,
                    "box_cx": 1.0,
                    "box_cy": 2.0,
                    "box_cz": 3.0,
                    "box_size_x": 22.0,
                    "box_size_y": 22.0,
                    "box_size_z": 22.0,
                    "receptor_pdb": shared.name,
                    "receptor_pdbqt": shared.name,
                    "pose_pdbqt": shared.name,
                    "ligand_pdbqt": shared.name,
                }
            )
    return pd.DataFrame(rows)


def pdb_atom(
    record: str,
    serial: int,
    atom_name: str,
    resname: str,
    x: float,
    y: float,
    z: float,
    element: str,
) -> str:
    return (
        f"{record:<6}{serial:5d} {atom_name:^4s} {resname:>3s} A"
        f"{1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        f"{1.00:6.2f}{0.00:6.2f}          {element:>2s}\n"
    )


def cli_case(root: Path, valid_pose: bool, ligands: tuple[str, ...]) -> tuple[Path, Path]:
    receptor = nonempty(
        root / "receptor.pdb",
        pdb_atom("ATOM", 1, "C", "ALA", 0.0, 0.0, 0.0, "C"),
    )
    if valid_pose:
        pose_text = (
            "MODEL        1\n"
            + pdb_atom("HETATM", 1, "C1", "LIG", 1.0, 0.0, 0.0, "C")
            + "ENDMDL\n"
        )
    else:
        pose_text = "MODEL        1\nENDMDL\n"
    pose = nonempty(root / "pose.pdbqt", pose_text)
    receptor_pdbqt = nonempty(root / "receptor.pdbqt")
    ligand_pdbqt = nonempty(root / "ligand.pdbqt")

    rows = []
    for ligand in ligands:
        rows.append(
            {
                "inchikey": ligand,
                "receptor": "rec_a",
                "state_arm": "state_a",
                "vina_score": -7.0,
                "box_cx": 0.0,
                "box_cy": 0.0,
                "box_cz": 0.0,
                "box_size_x": 22.0,
                "box_size_y": 22.0,
                "box_size_z": 22.0,
                "receptor_pdb": str(receptor),
                "receptor_pdbqt": str(receptor_pdbqt),
                "pose_pdbqt": str(pose),
                "ligand_pdbqt": str(ligand_pdbqt),
            }
        )
    manifest = root / "complex_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    ligand_table = root / "ligands.csv"
    pd.DataFrame(
        {
            "inchikey": list(ligands),
            "smiles_canon": ["C" * (index + 2) for index in range(len(ligands))],
        }
    ).to_csv(ligand_table, index=False)
    return manifest, ligand_table


class ComplexManifestIntegrityTests(unittest.TestCase):
    def test_valid_cartesian_manifest_resolves_repo_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checked = features.validate_complex_manifest(
                manifest_frame(root),
                root=root,
            )
            self.assertEqual(len(checked), 4)
            self.assertTrue(Path(checked.iloc[0]["receptor_pdb"]).is_absolute())

    def test_rejects_nonfinite_duplicate_and_unequal_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = manifest_frame(root)

            with self.subTest("nonfinite"):
                broken = base.copy()
                broken.loc[0, "box_cx"] = np.inf
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    features.validate_complex_manifest(broken, root=root)

            with self.subTest("duplicate"):
                broken = pd.concat([base, base.iloc[[0]]], ignore_index=True)
                with self.assertRaisesRegex(ValueError, "duplicate triple"):
                    features.validate_complex_manifest(broken, root=root)

            with self.subTest("coverage"):
                broken = base.drop(index=3)
                with self.assertRaisesRegex(ValueError, "unequal state/receptor coverage"):
                    features.validate_complex_manifest(broken, root=root)

    def test_requires_complete_valid_smiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "ligands.csv"
            pd.DataFrame(
                {"inchikey": ["L1", "L2"], "smiles_canon": ["CC", "not_smiles"]}
            ).to_csv(table, index=False)
            with self.assertRaisesRegex(ValueError, "invalid"):
                features.load_smiles_map(table, {"L1", "L2"}, root=root)

            pd.DataFrame(
                {"inchikey": ["L1"], "smiles_canon": ["CC"]}
            ).to_csv(table, index=False)
            with self.assertRaisesRegex(ValueError, "missing"):
                features.load_smiles_map(table, {"L1", "L2"}, root=root)


class GraphPublicationTests(unittest.TestCase):
    def test_output_triples_must_match_exactly_and_graph_ids_are_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_a = nonempty(root / "a.pkl")
            graph_b = nonempty(root / "b.pkl")
            frame = pd.DataFrame(
                [
                    {
                        "graph_id": "L1__rec_a__state_a",
                        "ligand_id": "L1",
                        "receptor_id": "rec_a",
                        "state_arm": "state_a",
                        "file_path": graph_a.name,
                    },
                    {
                        "graph_id": "L2__rec_a__state_a",
                        "ligand_id": "L2",
                        "receptor_id": "rec_a",
                        "state_arm": "state_a",
                        "file_path": graph_b.name,
                    },
                ]
            )
            expected = {
                ("L1", "rec_a", "state_a"),
                ("L2", "rec_a", "state_a"),
            }
            features.validate_graph_manifest(frame, expected, root=root)

            with self.assertRaisesRegex(ValueError, "does not exactly match"):
                features.validate_graph_manifest(frame.iloc[[0]], expected, root=root)

            duplicate_ids = frame.copy()
            duplicate_ids.loc[1, "graph_id"] = duplicate_ids.loc[0, "graph_id"]
            with self.assertRaisesRegex(ValueError, "duplicate graph_id"):
                features.validate_graph_manifest(duplicate_ids, expected, root=root)

    def test_limit_builds_exact_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, ligands = cli_case(root, valid_pose=True, ligands=("L1", "L2"))
            graph_dir = root / "graphs"
            output = root / "graph_manifest.csv"
            argv = [
                "build_complex_features.py",
                "--manifest", str(manifest),
                "--internal-csv", str(ligands),
                "--graph-dir", str(graph_dir),
                "--manifest-out", str(output),
                "--max-workers", "1",
                "--limit", "1",
                "--skip-split-tags",
            ]
            with mock.patch.object(sys, "argv", argv):
                features.main()
            built = pd.read_csv(output)
            self.assertEqual(len(built), 1)
            self.assertEqual(built.iloc[0]["ligand_id"], "L1")

    def test_worker_failure_removes_stale_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, ligands = cli_case(root, valid_pose=False, ligands=("L1",))
            output = nonempty(root / "graph_manifest.csv", "stale\n")
            argv = [
                "build_complex_features.py",
                "--manifest", str(manifest),
                "--internal-csv", str(ligands),
                "--graph-dir", str(root / "graphs"),
                "--manifest-out", str(output),
                "--max-workers", "1",
                "--skip-split-tags",
            ]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(RuntimeError, "Graph worker failed"):
                    features.main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

