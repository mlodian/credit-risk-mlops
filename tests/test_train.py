"""
Smoke test for the training pipeline. Trains on a small synthetic sample
in a temporary directory (never touching the real models/ or data/ dirs)
and checks that artifacts and metrics come out sane. This is what CI runs
on every push - see .github/workflows/ci.yml.
"""

import json
import tempfile
import unittest
from pathlib import Path

from src import config
from src.data_generation import generate_credit_risk_data
from src.train import train


class TestTrainingPipeline(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        tmp_path = Path(self.tmpdir.name)

        # Redirect model/report output to a scratch directory for this test only.
        self._orig_models_dir = config.MODELS_DIR
        self._orig_model_path = config.MODEL_PATH
        self._orig_preprocessor_path = config.PREPROCESSOR_PATH
        self._orig_metadata_path = config.METADATA_PATH

        config.MODELS_DIR = tmp_path / "models"
        config.MODEL_PATH = config.MODELS_DIR / "model.joblib"
        config.PREPROCESSOR_PATH = config.MODELS_DIR / "preprocessor.joblib"
        config.METADATA_PATH = config.MODELS_DIR / "model_metadata.json"

        self.data_path = tmp_path / "train.csv"
        df = generate_credit_risk_data(n_rows=1500, seed=42)
        df.to_csv(self.data_path, index=False)

    def tearDown(self):
        config.MODELS_DIR = self._orig_models_dir
        config.MODEL_PATH = self._orig_model_path
        config.PREPROCESSOR_PATH = self._orig_preprocessor_path
        config.METADATA_PATH = self._orig_metadata_path

    def test_training_produces_artifacts(self):
        train(data_path=self.data_path, model_version="test-0.0.1")
        self.assertTrue(config.MODEL_PATH.exists())
        self.assertTrue(config.PREPROCESSOR_PATH.exists())
        self.assertTrue(config.METADATA_PATH.exists())

    def test_metadata_contains_expected_fields(self):
        metadata = train(data_path=self.data_path, model_version="test-0.0.1")
        for key in ["model_version", "trained_at_utc", "metrics", "features", "quality_gate_passed"]:
            self.assertIn(key, metadata)
        self.assertIn("test_roc_auc", metadata["metrics"])

    def test_model_beats_random_baseline(self):
        # On this synthetic dataset the model should comfortably beat AUC=0.5.
        metadata = train(data_path=self.data_path, model_version="test-0.0.1")
        self.assertGreater(metadata["metrics"]["test_roc_auc"], 0.6)


if __name__ == "__main__":
    unittest.main()
