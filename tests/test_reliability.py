import unittest
import numpy as np
import torch
from scripts.explain_prediction import integrated_gradients
from src.uncertainty import QuantileGRU, bounds, correction, encode, endpoints, pinball


class ReliabilityTests(unittest.TestCase):
    def test_causal_fill_and_padding(self):
        x = torch.tensor([[[99.], [float("nan")], [2.], [float("nan")], [7.]]])
        mask = torch.tensor([[False, True, True, True, True]])
        expected = torch.tensor([[[0.,0.], [0.,0.], [2.,1.], [2.,0.], [7.,1.]]])
        torch.testing.assert_close(encode(x, mask), expected)

    def test_independent_units(self):
        data = {"engine": np.array([1, 1, 1, 2, 2, 3])}
        indices = endpoints(data, 42)
        np.testing.assert_array_equal(data["engine"][indices], [1, 2, 3])
        np.testing.assert_array_equal(endpoints(data, 42), indices)

    def test_conformal_rank_and_clipping(self):
        pred = np.tile([2., 5., 8.], (15, 1))
        y = np.full(15, 5.)
        y[0] = 12.
        margin = correction(pred, y)
        self.assertEqual(margin, 4.)
        np.testing.assert_array_equal(bounds(pred, margin, 11)[0], [0, 5, 11])
        with self.assertRaises(ValueError):
            correction(pred[:3], y[:3])

    def test_pinball(self):
        self.assertAlmostEqual(pinball(torch.tensor([[1., 3., 5.]]), torch.tensor([3.])).item(), .2/3)

    def test_order_and_padding(self):
        net = QuantileGRU(3, 125).eval()
        x = torch.randn(1, 8, 3)
        mask = torch.tensor([[False]*3 + [True]*5])
        pred = net(encode(x, mask), mask)
        self.assertTrue((pred.diff() >= 0).all() and (pred >= 0).all() and (pred <= 125).all())
        torch.testing.assert_close(pred, net(encode(x[:, 3:], mask[:, 3:]), mask[:, 3:]))

    def test_attribution_completeness(self):
        torch.manual_seed(42)
        net = QuantileGRU(3, 125).eval()
        x = torch.randn(1, 8, 3)
        mask = torch.ones(1, 8, dtype=torch.bool)
        attr = integrated_gradients(net, x, mask)
        diff = net(encode(x, mask), mask) - net(encode(torch.zeros_like(x), mask), mask)
        torch.testing.assert_close(attr.sum(), diff[0, 1], atol=.001, rtol=0)
