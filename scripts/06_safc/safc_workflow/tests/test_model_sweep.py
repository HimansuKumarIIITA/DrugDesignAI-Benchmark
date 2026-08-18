from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


train = load_module("train", ROOT / "workflow" / "training" / "dnn.py")
sweep = load_module("sweep", ROOT / "workflow" / "train_models.py")


class ResamplingTests(unittest.TestCase):
    def test_balanced_bootstrap_equalizes_class_counts(self):
        frame = pd.DataFrame({"row_idx": range(5), "label": [0, 0, 0, 0, 1]})
        selected = train.sample_balanced_bootstrap_indices(frame, seed=17)
        counts = frame.set_index("row_idx").loc[selected, "label"].value_counts().to_dict()
        self.assertEqual(counts, {0: 4, 1: 4})


class ValidationTests(unittest.TestCase):
    def test_existing_labels_must_be_exactly_binary(self):
        with self.assertRaisesRegex(ValueError, "exactly 0 or 1"):
            train.strict_binary_labels(pd.Series([0, 1, 2]), "labels.csv")
        with self.assertRaisesRegex(ValueError, "exactly 0 or 1"):
            train.strict_binary_labels(pd.Series([0.0, 0.5, 1.0]), "labels.csv")

    def test_cv_fails_when_minority_class_cannot_fill_folds(self):
        frame = pd.DataFrame({
            "ligand_id": [f"L{idx}" for idx in range(6)],
            "smiles_canon": ["CC", "CCC", "CCCC", "N", "NN", "NNN"],
            "label": [0, 0, 0, 0, 1, 1],
        })
        with self.assertRaisesRegex(ValueError, "at least 3 samples in each class"):
            train.validated_cv_splits(
                frame, frame["label"].to_numpy(), n_folds=3, seed=3, mode="random"
            )

    def test_acyclic_scaffold_groups_use_canonical_smiles(self):
        frame = pd.DataFrame({
            "ligand_id": ["A", "B", "C"],
            "smiles_canon": ["CC", "CC", "CCC"],
        })
        groups = train.scaffold_groups(frame)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_dnn_checkpoint_persists_fold_scaler(self):
        rng = np.random.default_rng(11)
        X_train = rng.normal(size=(8, 4)).astype(np.float32)
        y_train = np.asarray([0, 1] * 4, dtype=np.float32)
        X_val = rng.normal(size=(4, 4)).astype(np.float32)
        y_val = np.asarray([0, 1, 0, 1], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "fold1.pt"
            metrics, predictions, scaler = train.train_one_model(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                in_dim=4,
                epochs=1,
                batch_size=4,
                lr=1e-3,
                device=train.torch.device("cpu"),
                loss_name="bce",
                focal_gamma=2.0,
                focal_alpha=None,
                seed=7,
                deterministic=True,
                feature_scale="robust",
                feature_block="all",
                aggregator="mean",
                state_arms=["state_a"],
                checkpoint_path=checkpoint,
            )
            self.assertTrue(checkpoint.is_file())
            scaler_path = checkpoint.with_suffix(".scaler.joblib")
            self.assertTrue(scaler_path.is_file())
            saved_scaler = joblib.load(scaler_path)
            np.testing.assert_allclose(
                scaler.transform(X_val), saved_scaler.transform(X_val)
            )
            self.assertEqual(predictions.shape, (4,))
            self.assertIn("auc_roc", metrics)


class SelectionTests(unittest.TestCase):
    def test_cache_requires_complete_portable_inference_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            metrics_path = run_dir / "metrics_cv.json"
            with open(metrics_path, "w") as handle:
                json.dump({"n_samples": 4, "oof": {"auc_roc": 0.5}}, handle)
            (run_dir / "model_meta.json").write_text("{}")
            (run_dir / "predictions_cv.csv").write_text("inchikey,y_pred\n")
            checkpoint = run_dir / "checkpoints" / "fold1.joblib"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"model")
            with open(run_dir / "inference_manifest.json", "w") as handle:
                json.dump({
                    "members": [{"checkpoint": "checkpoints/fold1.joblib"}]
                }, handle)
            self.assertTrue(sweep.cached_run_is_complete(run_dir, metrics_path))

            with open(run_dir / "inference_manifest.json", "w") as handle:
                json.dump({"members": [{"checkpoint": str(checkpoint)}]}, handle)
            self.assertFalse(sweep.cached_run_is_complete(run_dir, metrics_path))

    def test_label_source_auto_detects_supported_schemas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            label_csv = root / "labels.csv"
            pactivity_csv = root / "pactivity.csv"
            pd.DataFrame({"inchikey": ["A"], "label": [1]}).to_csv(label_csv, index=False)
            pd.DataFrame({"inchikey": ["A"], "pActivity": [7.5]}).to_csv(
                pactivity_csv, index=False
            )
            self.assertEqual(sweep.resolve_label_source(label_csv, "auto"), "label")
            self.assertEqual(
                sweep.resolve_label_source(pactivity_csv, "auto"), "pactivity"
            )

    def test_selection_rewards_cross_split_robustness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = {
                "rf__none__random__mean": (0.90, 0.90),
                "rf__none__scaffold__mean": (0.80, 0.80),
                "svm__none__random__mean": (0.99, 0.99),
                "svm__none__scaffold__mean": (0.60, 0.60),
            }
            for run_name, (auc_roc, auc_pr) in candidates.items():
                run_dir = root / run_name
                run_dir.mkdir()
                with open(run_dir / "metrics_cv.json", "w") as handle:
                    json.dump({
                        "n_samples": 40,
                        "oof": {
                            "auc_roc": auc_roc,
                            "auc_pr": auc_pr,
                            "balanced_acc": 0.5,
                        },
                    }, handle)
            ranking = sweep.select_primary(root, ["random", "scaffold"])
            self.assertEqual(ranking.iloc[0]["model"], "rf")
            self.assertTrue((root / "primary_model.json").exists())
            with open(root / "primary_model.json") as handle:
                selection = json.load(handle)
            self.assertFalse(
                Path(selection["primary_model"]["inference_run_directory"]).is_absolute()
            )

    def test_selection_uses_only_current_candidate_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            current_paths = []
            for split in ("random", "scaffold"):
                run_dir = root / f"rf__none__{split}__mean"
                run_dir.mkdir()
                metrics_path = run_dir / "metrics_cv.json"
                with open(metrics_path, "w") as handle:
                    json.dump({
                        "n_samples": 20,
                        "oof": {"auc_roc": 0.7, "auc_pr": 0.7, "balanced_acc": 0.5},
                    }, handle)
                current_paths.append(metrics_path)
            for split in ("random", "scaffold"):
                stale_dir = root / f"svm__none__{split}__mean"
                stale_dir.mkdir()
                with open(stale_dir / "metrics_cv.json", "w") as handle:
                    json.dump({
                        "n_samples": 20,
                        "oof": {"auc_roc": 0.99, "auc_pr": 0.99, "balanced_acc": 0.9},
                    }, handle)

            ranking = sweep.select_primary(
                root, ["random", "scaffold"], metrics_paths=current_paths
            )
            self.assertEqual(ranking["model"].tolist(), ["rf"])
            self.assertEqual(set(pd.read_csv(root / "all_runs.csv")["model"]), {"rf"})

    def test_feature_contents_are_part_of_input_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            feature = root / "feature.pkl"
            feature.write_bytes(b"first")
            manifest = root / "manifest.csv"
            pd.DataFrame({"file_path": ["feature.pkl"]}).to_csv(manifest, index=False)
            labels = root / "labels.csv"
            pd.DataFrame({"inchikey": ["A"], "label": [1]}).to_csv(labels, index=False)
            first = sweep.fingerprint_inputs(manifest, labels)
            feature.write_bytes(b"second")
            second = sweep.fingerprint_inputs(manifest, labels)
            self.assertNotEqual(
                first["graph_manifest"]["feature_files_sha256"],
                second["graph_manifest"]["feature_files_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
