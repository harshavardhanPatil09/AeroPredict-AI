"""Compatibility, failure handling and scoring for saved models."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.checkpoints import load_checkpoint, save_checkpoint
from src.config import BASE, CFG
from src.evaluation import metrics, interval_metrics, hybrid_metrics
from src.model_factory import build_model


class EvaluationTests(unittest.TestCase):
    def test_reject_bad_inputs(self):
        for target, pred in [([], []), ([1], [1, 2]), ([1], [[1]]), ([1], [np.nan])]:
            with self.assertRaises(ValueError):
                metrics(target, pred)
        with self.assertRaises(ValueError):
            interval_metrics([1], [2], [0])

    def test_inclusive_bounds(self):
        result = interval_metrics([1, 2, 4], [1, 1, 1], [2, 2, 2])
        self.assertEqual(result, dict(hits=2, coverage=2/3, width=1.))

    def test_target_selection(self):
        pred = [[125, 120, 125, 130]]
        scores = hybrid_metrics([180], pred, 125, capped=True)
        self.assertEqual(scores["rmse"], 55)
        self.assertEqual(scores["bias"], -55)
        self.assertEqual(scores["capped_rmse"], 0)
        self.assertEqual(scores["raw_coverage"], 1)
        self.assertEqual(hybrid_metrics([180], pred, 125, capped=False)["raw_coverage"], 0)
        with self.assertRaises(ValueError):
            hybrid_metrics([180], [[125, 120, 131, 130]], 125, capped=True)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.pt"
        self.channels = len(BASE["sensors"])

    def test_interrupted_save_preserves_original(self):
        model = build_model("gru", self.channels)
        save_checkpoint(self.path, model)
        before = self.path.read_bytes()
        with patch("src.checkpoints.torch.save", side_effect=OSError("write interrupted")):
            with self.assertRaises(OSError):
                save_checkpoint(self.path, model)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        restored, _ = load_checkpoint("gru", self.path, self.channels)
        self.assertFalse(restored.training)
        torch.testing.assert_close(restored.state_dict(), model.state_dict())

    def test_bad_weights(self):
        model = build_model("gru", self.channels)
        save_checkpoint(self.path, model)
        with self.assertRaises(ValueError):
            load_checkpoint("lstm", self.path, self.channels)
        with torch.no_grad():
            next(model.parameters()).fill_(float("nan"))
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, model)
        torch.save(model.state_dict(), self.path)
        with self.assertRaises(ValueError):
            load_checkpoint("gru", self.path, self.channels)

    def test_hybrid_metadata(self):
        params = CFG["base"]
        model = build_model("hybrid", self.channels, subset="FD002", params=params)
        save_checkpoint(self.path, model, subset="FD002", seed=42, params=params)
        restored, meta = load_checkpoint("hybrid", self.path, subset="FD002", seed=42)
        torch.testing.assert_close(model.state_dict(), restored.state_dict())
        self.assertEqual(meta["sensors"], BASE["sensors"])
        for subset, seed in [("FD004", 42), ("FD002", 123)]:
            with self.assertRaises(ValueError):
                load_checkpoint("hybrid", self.path, subset=subset, seed=seed)

    def test_embedded_calibration(self):
        model = build_model("quantile", self.channels)
        calibration = dict(BASE, margin=2.5, nominal=.9)
        save_checkpoint(self.path, model, calibration=calibration)
        self.path.with_name("calibration.json").write_text("{}")
        restored, meta = load_checkpoint("quantile", self.path)
        torch.testing.assert_close(model.state_dict(), restored.state_dict())
        self.assertEqual(meta, calibration)
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, model, calibration=dict(calibration, margin=-1))

    def test_tree_json(self):
        from src.datasets import OUT
        model, _ = load_checkpoint("xgboost", OUT / "xgboost.json")
        path = self.path.with_suffix(".json")
        save_checkpoint(path, model)
        restored, _ = load_checkpoint("xgboost", path)
        self.assertEqual(model.num_boosted_rounds(), restored.num_boosted_rounds())
