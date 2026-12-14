import unittest
import numpy as np
import torch
from src.models import features, LifeEstimator, metrics


class ModelTests(unittest.TestCase):
    def test_causal_statistics_with_padding(self):
        x = np.array([[[90.], [2.], [5.]], [[70.], [50.], [3.]]])
        mask = np.array([[False, True, True], [False, False, True]])
        np.testing.assert_allclose(features(x, mask), [[5, 3.5, 2.25, 3, 3], [3, 3, 0, 0, 0]])

    def test_lstm_ignores_padding(self):
        model = LifeEstimator(14).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 34113)
        x = torch.randn(2, 30, 14)
        mask = torch.ones(2, 30, dtype=torch.bool)
        mask[0, :27] = False
        with torch.no_grad():
            output = model(x, mask)
            self.assertTrue((output >= 0).all())
            torch.testing.assert_close(output[:1], model(x[:1, 27:], mask[:1, 27:]))

    def test_error_direction(self):
        scores = metrics(np.array([13, 0]), np.array([0, 10]))
        self.assertAlmostEqual(scores["PHM"], 2 * np.expm1(1))
        self.assertEqual(scores["Bias"], -1.5)
        self.assertEqual(scores["MAE"], 11.5)
        self.assertAlmostEqual(scores["RMSE"], np.sqrt(134.5))
