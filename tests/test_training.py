"""Short training checks run in memory or in a temporary checkpoint folder."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import BASE, CFG
from src.datasets import load, matrix, tensors
from src.model_factory import build_model
from src.training import fit_model, fit_network, predict_hybrid


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def sample(name):
            return {k: v[::100][:32].copy() for k, v in load(name).items()}
        cls.train, cls.val = sample("train"), sample("validation")

    def test_point_models_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("lstm", "gru", "cnn_gru", "attention"):
                with self.subTest(name=name):
                    path = Path(tmp) / f"{name}.pt"
                    result = fit_model(name, tensors(self.train), tensors(self.val),
                                       checkpoint=path, epochs=1)
                    self.assertEqual(result.selected_epoch, 1)
                    net = build_model(name, len(BASE["sensors"]))
                    net.load_state_dict(torch.load(path, weights_only=True))
                    net.eval()
                    x, mask, _ = tensors(self.val)
                    torch.testing.assert_close(net(x, mask), result.model(x, mask))

    def test_context_and_seed(self):
        def batch(data):
            x, mask, y = tensors(data)
            return x, mask, torch.from_numpy(data["settings"]).float(), y
        def run():
            return fit_model("attention", batch(self.train), batch(self.val), seed=12, epochs=2)
        self.assertEqual(run().history, run().history)

    def test_fixed_length_quantile(self):
        result = fit_model("quantile", self.train, epochs=2)
        self.assertEqual(result.metric, "training_loss")
        self.assertEqual(result.selected_epoch, 2)
        self.assertTrue(np.isfinite(result.history).all())
        with self.assertRaises(ValueError):
            fit_model("quantile", self.train, self.val)

    def test_tree(self):
        result = fit_model("xgboost", self.train, self.val, epochs=2)
        self.assertEqual(result.model.num_boosted_rounds(), result.selected_epoch)
        self.assertTrue(np.isfinite(result.model.predict(matrix(self.val))).all())

    def test_hybrid_selection_uses_full_life(self):
        def batch(data):
            x, mask, _ = tensors(data)
            return (x.flip(1), mask.flip(1), torch.from_numpy(data["settings"]).float(),
                    torch.from_numpy(data["rul"]).float(), torch.from_numpy(data["engine"]))
        validation = batch(self.val)
        for capped in (True, False):
            params = dict(CFG["base"], capped=capped, sensor_dropout=True)
            result = fit_model("hybrid", batch(self.train), validation, epochs=2,
                               subset="FD002", params=params)
            errors = predict_hybrid(result.model, validation)[:, 0] - validation[3]
            self.assertAlmostEqual(errors.square().mean().sqrt().item(), min(result.history))

    def test_early_stopping_restores_best_weights(self):
        net = torch.nn.Linear(1, 1)
        weights = []
        def score(model):
            weights.append(model.weight.clone())
            return len(weights)
        result = fit_network(net, 1, lambda model, idx: model.weight.sum(),
                             epochs=10, batch_size=1, lr=.01, validation=score, patience=2)
        self.assertEqual(result.history, [1., 2., 3.])
        torch.testing.assert_close(result.model.weight, weights[0])

    def test_invalid_requests(self):
        for name in ("missing", "hybrid"):
            with self.assertRaises(ValueError):
                build_model(name, 14)
        with self.assertRaises(ValueError):
            fit_model("gru", (), (), epochs=0)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            fit_network(torch.nn.Linear(1, 1), 1, lambda net, idx: net.weight.sum()*float("nan"),
                        epochs=1, batch_size=1, lr=.01)
