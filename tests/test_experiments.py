import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from src.experiment_data import CFG, partition, prepare, windows
from src.hybrid import Hybrid


class ExperimentTests(unittest.TestCase):
    def test_training_only_statistics(self):
        rows = np.zeros((6,26))
        rows[:,0] = [1,1,2,2,3,3]
        rows[:,1] = [1,2]*3
        rows[:,5] = [1,3,100,100,200,200]
        parts = dict(train=[1], validation=[2], calibration=[3])
        with tempfile.TemporaryDirectory() as tmp, patch("src.experiment_data.ROOT", Path(tmp)), \
                patch("src.experiment_data.source", return_value=rows), \
                patch("src.experiment_data.partition", return_value=parts):
            scaled, _ = prepare.__wrapped__("FD003")
            np.testing.assert_array_equal(scaled[:,5], [-1,1,98,98])
            self.assertTrue(np.isfinite(scaled).all())

    def test_reserved_data_unavailable(self):
        for group in ("test", "calibration"):
            with self.assertRaises(ValueError):
                windows("FD004", CFG["base"], group)

    def test_group_assignments(self):
        for subset, (n, v, c, _) in CFG["subsets"].items():
            parts = partition(subset)
            self.assertEqual(list(map(len, parts.values())), [n, v, c])
            self.assertEqual(sorted(sum(parts.values(), [])), list(range(1, n+v+c+1)))

    def test_causal_windows(self):
        rows = np.zeros((8, 26))
        rows[:, 0] = [1]*4 + [2]*4
        rows[:, 1] = [1,2,3,4]*2
        rows[:, 6] = np.arange(1, 9)
        with patch("src.experiment_data.prepare", return_value=(rows, {"validation": [1, 2]})):
            x, mask, _, rul, units = windows("FD001", {**CFG["base"], "window":3}, "validation")
        self.assertEqual(x[4,:,0].tolist(), [5,0,0])
        self.assertEqual(x[7,:,0].tolist(), [6,7,8])
        self.assertEqual(mask[5].tolist(), [True,True,False])
        self.assertEqual(rul.tolist(), [3,2,1,0]*2)
        self.assertEqual(units.tolist(), [1]*4+[2]*4)

    def test_padding_and_quantiles(self):
        x = torch.randn(2, 15, 14)
        settings = torch.randn(2, 3)
        mask = torch.arange(15)[None,:].expand(2,-1) < 7
        for params in [CFG["base"], {**CFG["base"], "filters":0, "attention":False}]:
            net = Hybrid(14, params, True).eval()
            pred = net(x, mask, settings)
            torch.testing.assert_close(pred, net(x[:,:7], mask[:,:7], settings))
            self.assertTrue((pred >= 0).all() and (pred[:,1:].diff(dim=1) >= 0).all())
