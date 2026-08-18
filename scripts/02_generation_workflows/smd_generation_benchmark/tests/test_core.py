from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from smd_benchmark.adapters import METHODS, RunContext, command, prepare
from smd_benchmark.config import expand, load_config, method_config
from smd_benchmark.manifest import Target, load_manifest
from smd_benchmark.runner import ARTIFACT_PATTERNS


class CoreTests(unittest.TestCase):
    def test_twelve_methods_are_registered(self):
        self.assertEqual(len(METHODS), 12)
        self.assertEqual(len(set(METHODS)), 12)

    def test_relative_config_and_manifest_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"methods": {}}), encoding="utf-8")
            config = load_config(config_path)
            self.assertEqual(expand("upstreams/model", Path(config["_config_dir"])), root / "upstreams/model")

            data = root / "data"
            data.mkdir()
            for name in ("protein.pdb", "ligand.sdf", "pocket.pdb"):
                (data / name).write_text("x", encoding="utf-8")
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "index", "target_id", "protein_path", "ligand_path", "pocket_path", "reference_smiles"
                ])
                writer.writeheader()
                writer.writerow({"index": 1, "target_id": "target", "protein_path": "data/protein.pdb",
                                 "ligand_path": "data/ligand.sdf", "pocket_path": "data/pocket.pdb",
                                 "reference_smiles": "CCO"})
            target = load_manifest(manifest)[0]
            self.assertEqual(target.protein_path, data / "protein.pdb")
            self.assertEqual(target.reference_smiles, "CCO")


    def test_all_adapter_commands_and_output_contracts(self):
        harness_root = Path(__file__).resolve().parents[1]
        config = load_config(harness_root / "config.example.json")
        self.assertEqual(set(config["methods"]), set(METHODS))
        self.assertEqual(set(ARTIFACT_PATTERNS), set(METHODS))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "upstream"
            repo.mkdir()
            protein = root / "protein.pdb"
            ligand = root / "ligand.sdf"
            pocket = root / "pocket.pdb"
            for path in (protein, ligand, pocket):
                path.write_text("test\n", encoding="utf-8")
            target = Target(
                index=1,
                target_id="contract_test",
                protein_path=protein,
                ligand_path=ligand,
                pocket_path=pocket,
                reference_smiles="CCO",
                raw={"pocket_center": "1.0,2.0,3.0"},
            )
            common = {
                "repo": str(repo), "python": "python3", "checkpoint": "model.ckpt",
                "model": "model.ckpt", "sampling_config": "sampling.yml",
                "backbone_checkpoint": "backbone.ckpt", "backbone_config": "backbone.yml",
                "data_dir": "runtime-data", "helper": str(harness_root / "helpers/shepherd_generate.py"),
            }
            for method in METHODS:
                output = root / "outputs" / method
                context = RunContext(method, target, output, 100, 2026, 0,
                                     dict(common), harness_root, dry_run=True)
                prepare(context)
                argv, cwd, env = command(context)
                self.assertTrue(argv, method)
                self.assertEqual(cwd, repo, method)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0", method)
                self.assertTrue(any(str(output) in item for item in argv), method)
                legacy_root = str(Path("/") / "data" / "legacy-user")
                self.assertFalse(any(legacy_root in item for item in argv), method)



if __name__ == "__main__":
    unittest.main()

