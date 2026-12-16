"""Independent checks for the predictor shared by API replay and CLI inference."""
import csv
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend import app
from src.config import PROJECT
from src.data_loading import validation_rows
from src.evaluation import metrics
from src.inference import Predictor
from src.workflows import evaluate


class InferenceTests(unittest.TestCase):
    def test_baseline_csv_predictions_match_saved_reference(self):
        rows = validation_rows("FD001")[7][:240]
        with (PROJECT / "artifacts/predictions.csv").open() as stream:
            reference = [r for r in csv.DictReader(stream) if r["engine"] == "7"][:240]
        for name, label in [("lstm", "LSTM"), ("xgboost", "XGBoost"), ("gru", "GRU"),
                            ("cnn_gru", "CNN-GRU"), ("attention", "CNN-GRU + attention")]:
            with self.subTest(model=name):
                history = Predictor(name, "FD001").from_rows(rows)["history"]
                np.testing.assert_allclose([p[1] for p in history], [float(r[label]) for r in reference],
                                           rtol=0, atol=.0001)
                self.assertTrue(all(low is high is None for low, _, high in history))

    def test_padding_and_future_readings(self):
        for name in ("quantile", "hybrid", "hybrid_full"):
            predictor = Predictor(name, "FD001")
            rows = validation_rows("FD001")[7][:80].copy()
            original = predictor.from_rows(rows)["history"]
            rows[35:, 5:] += 2
            modified = predictor.from_rows(rows)["history"]
            self.assertEqual(original[:35], modified[:35])
            readings, context = predictor.normalize(rows)
            _, mask, _ = predictor.windows(readings, context, 1)
            self.assertEqual(mask.sum().item(), 1)
            self.assertTrue(mask[0, -1 if name == "quantile" else 0])
            with self.assertRaises(ValueError):
                predictor.windows(readings, context, 81)

    def test_dashboard_comparison_matches_cli_and_reference(self):
        with TestClient(app.app) as client:
            scores = client.get("/api/models/metrics?dataset=FD001&target=capped").json()
        with (PROJECT / "artifacts/predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        reference = metrics([float(r["capped"]) for r in rows], [float(r["LSTM"]) for r in rows])
        for name, label in [("lstm", "LSTM"), ("quantile", "Quantile GRU"),
                            ("hybrid", "Hybrid · capped"), ("hybrid_full", "Hybrid · full")]:
            result = evaluate(name, "FD001", 42, target="capped")
            for key in reference:
                self.assertAlmostEqual(result[key], scores[label][key])
                if name == "lstm":
                    np.testing.assert_allclose(result[key], reference[key], rtol=1e-5)

    def test_missing_comparison_weights(self):
        with patch.object(app.ai, "comparisons", side_effect=FileNotFoundError), TestClient(app.app) as client:
            self.assertEqual(client.get("/api/models/metrics").status_code, 503)
