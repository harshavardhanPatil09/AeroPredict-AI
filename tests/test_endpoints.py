"""Independent checks of endpoint extraction, alignment and saved benchmark scores."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.evaluate_endpoints import OUT, references
from src.endpoints import last_windows


class EndpointTests(unittest.TestCase):
    def test_interleaved_units_and_padding(self):
        rows = np.zeros((6, 26))
        rows[:, :2] = [(2, 1), (1, 1), (2, 2), (1, 2), (2, 3), (2, 4)]
        windows, mask = last_windows(rows, 2, 3)
        np.testing.assert_array_equal(windows[:, :, 1], [[0, 1, 2], [2, 3, 4]])
        np.testing.assert_array_equal(mask, [[False, True, True], [True]*3])
        np.testing.assert_array_equal(windows[:, -1, 0], [1, 2])

    def test_invalid_references(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "labels.txt"
            for content in ("1", "1 2", "1\n-1", "1\n1.5", "1\nnan"):
                file.write_text(content)
                with self.assertRaises(ValueError):
                    references(file, 2)

    def test_published_results(self):
        report = (OUT / "results.md").read_text(encoding="utf-8")
        for subset, count, models in [("FD001", 100, 6), ("FD002", 259, 3)]:
            with (OUT / f"{subset}.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), count)
            actual = [int(r["actual"]) for r in rows]
            self.assertEqual([int(r["engine"]) for r in rows], list(range(1, count+1)))
            self.assertEqual([int(r["capped"]) for r in rows], [min(y, 125) for y in actual])
            raw = Path("data/raw")
            if (raw / f"RUL_{subset}.txt").exists():
                np.testing.assert_array_equal(actual, np.loadtxt(raw / f"RUL_{subset}.txt"))
                cycles = {}
                for line in (raw / f"test_{subset}.txt").read_text().splitlines():
                    if line.strip():
                        unit, cycle = line.split()[:2]
                        cycles[int(unit)] = int(cycle)
                self.assertEqual([int(r["cycle"]) for r in rows], [cycles[i] for i in sorted(cycles)])
            for model in list(rows[0])[4:4+models]:
                for label, key in [("Full", "actual"), ("Capped", "capped")]:
                    errors = [float(r[model])-int(r[key]) for r in rows]
                    rmse = math.sqrt(sum(d*d for d in errors)/count)
                    mae = sum(map(abs, errors))/count
                    bias = sum(errors)/count
                    phm = sum(math.exp(abs(d)/(13 if d < 0 else 10))-1 for d in errors)
                    near = [abs(d) for d,y in zip(errors,actual) if y <= 30]
                    self.assertIn(f"| {label} | {model} | {rmse:.2f} | {mae:.2f} | {bias:+.2f} | "
                                  f"{phm:,.2f} | {sum(near)/len(near):.2f} |", report)
            if subset == "FD001":
                covered = sum(float(r["lower"]) <= int(r["capped"]) <= float(r["upper"]) for r in rows)
                self.assertIn(f"{covered}/100 covered", report)
