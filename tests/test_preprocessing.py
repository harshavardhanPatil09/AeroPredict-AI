"""Run after pipeline.py prepare. Check exported arrays against the original rows."""
import json
import unittest
from pathlib import Path
import numpy as np
from src.preprocessing import validate, split_engines


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = np.loadtxt("data/raw/train_FD001.txt")
        cls.parts = json.loads(Path("data/splits/fd001.json").read_text())
        cls.config = json.loads(Path("configs/fd001.json").read_text())

    def test_reject_invalid_input(self):
        for column, value in [(1, 1), (1, 3), (7, np.nan), (0, 2)]:
            bad = self.rows[:2].copy()
            bad[1, column] = value
            with self.assertRaises(ValueError):
                validate(bad, 1)
        with self.assertRaises(ValueError):
            validate(self.rows[:, :-1])

    def test_disjoint_reproducible_ids(self):
        self.assertEqual(self.parts, split_engines(self.config["seed"]))
        self.assertEqual(list(map(len, self.parts.values())), [70, 15, 15])
        self.assertEqual(sorted(sum(self.parts.values(), [])), list(range(1, 101)))

    def test_training_only_scaler(self):
        train = self.rows[np.isin(self.rows[:, 0], self.parts["train"])]
        with np.load("artifacts/scaler.npz") as s:
            values = train[:, s["sensors"] + 4]
            np.testing.assert_allclose(values.mean(0), s["mean"])
            np.testing.assert_allclose(values.std(0), s["std"])

    def test_every_window_and_target(self):
        with np.load("artifacts/scaler.npz") as s:
            mean, std = s["mean"], s["std"]
        for name, ids in self.parts.items():
            with np.load(f"data/processed/{name}.npz") as saved:
                a = dict(saved)
            self.assertEqual(set(a["engine"]), set(ids))
            for unit in ids:
                rows = self.rows[self.rows[:, 0] == unit]
                idx = a["engine"] == unit
                n = len(rows)
                expected = (rows[:, np.array(self.config["sensors"]) + 4] - mean) / std
                offsets = np.arange(n)[:, None] + np.arange(1-self.config["window"], 1)
                mask = offsets >= 0
                np.testing.assert_array_equal(a["mask"][idx], mask)
                np.testing.assert_allclose(a["X"][idx], expected[offsets.clip(min=0)] * mask[..., None], atol=1e-6)
                np.testing.assert_array_equal(a["cycle"][idx], rows[:, 1])
                np.testing.assert_array_equal(a["settings"][idx], rows[:, 2:5])
                target = n - rows[:, 1]
                np.testing.assert_array_equal(a["rul"][idx], target)
                np.testing.assert_array_equal(a["capped"][idx], np.minimum(target, self.config["cap"]))
