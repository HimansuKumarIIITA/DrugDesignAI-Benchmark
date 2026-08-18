from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICT_SCRIPT = ROOT.parent / "braf_application" / "15_predict_generated_extra_trees.py"


def load_predict_module():
    spec = importlib.util.spec_from_file_location("predict_generated_extra_trees", PREDICT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


predictor = load_predict_module()


class PredictionReplayTests(unittest.TestCase):
    def test_load_input_accepts_its_own_published_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            pd.DataFrame({
                "tool": ["example"],
                "identifier": ["mol-1"],
                "smiles": ["CCO"],
            }).to_csv(path, index=False)
            first = predictor._load_input(path)
            first.to_csv(path, index=False)
            second = predictor._load_input(path)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(second.columns.tolist().count("source_row"), 1)
            self.assertEqual(second.columns.tolist().count("molecule_uid"), 1)

    def test_predict_defaults_to_published_artifacts_when_runtime_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "runtime"
            output.mkdir()
            published_manifest = root / "published_manifest.csv"
            published_features = root / "published_features.npz"
            published_manifest.touch()
            published_features.touch()
            with (
                mock.patch.object(predictor, "DEFAULT_PUBLISHED_MANIFEST", published_manifest),
                mock.patch.object(predictor, "DEFAULT_PUBLISHED_FEATURES", published_features),
            ):
                manifest, features = predictor._resolve_prediction_inputs(output, None, None)
            self.assertEqual(manifest, published_manifest)
            self.assertEqual(features, published_features)

    def test_predict_prefers_existing_runtime_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            runtime_manifest = output / "molecule_manifest.csv"
            runtime_features = output / "features" / "aggregated_mean.npz"
            runtime_features.parent.mkdir()
            runtime_manifest.touch()
            runtime_features.touch()
            manifest, features = predictor._resolve_prediction_inputs(output, None, None)
            self.assertEqual(manifest, runtime_manifest)
            self.assertEqual(features, runtime_features)


if __name__ == "__main__":
    unittest.main()
