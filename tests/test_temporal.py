import unittest
import numpy as np
import torch
from src.temporal import TemporalRegressor, VARIANTS
from study_conditions import cluster, nearest, whitening_matrix


class TemporalTests(unittest.TestCase):
    def test_whitening_correlated_training_features(self):
        x = np.random.default_rng(42).normal(size=(500, 3))
        x[:, 1] = x[:, 0] + .1 * x[:, 1]
        transform = whitening_matrix(x)
        np.testing.assert_allclose(np.cov(x @ transform, rowvar=False), np.eye(3), atol=1e-5)
        x[:, 2] = x[:, 1]
        self.assertTrue(np.isfinite(whitening_matrix(x)).all())

    def test_padding_and_context(self):
        torch.manual_seed(42)
        x = torch.randn(2, 30, 14)
        mask = torch.ones(2, 30, dtype=torch.bool)
        mask[0, :-4] = False
        settings = torch.randn(2, 3)
        for variant in VARIANTS.values():
            for size in (0, 3):
                with self.subTest(variant=variant, context=size), torch.no_grad():
                    model = TemporalRegressor(14, variant, size).eval()
                    pred = model(x, mask, settings)
                    short = model(x[:1, -4:], mask[:1, -4:], settings[:1])
                    torch.testing.assert_close(pred[:1], short)
                    self.assertTrue(torch.isfinite(pred).all() and (pred >= 0).all())

    def test_six_operating_conditions(self):
        settings = np.repeat(np.arange(6).reshape(-1, 1), 3, axis=1).astype(float)
        centers = cluster(np.repeat(settings, 4, axis=0))
        labels = nearest(settings + .03, centers)
        np.testing.assert_allclose(centers[labels], settings)
