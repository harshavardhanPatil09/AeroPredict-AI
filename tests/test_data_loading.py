"""Compatibility checks for configuration, raw histories and prepared windows."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.config import BASE, CFG, PROJECT, SPLITS, load_config
from src.data_loading import load_development, load_processed
from src.preprocessing import engine_split


class LoadingTests(unittest.TestCase):
    def test_config_rejects_incompatible_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for base, study in [
                (dict(BASE, sensors=[4, 4]), CFG),
                (dict(BASE, window=0), CFG),
                (BASE, dict(CFG, split_seed=BASE["seed"] + 1)),
                (BASE, dict(CFG, subsets=dict(CFG["subsets"], FD004=[174, 37, 38, 0]))),
            ]:
                (folder / "fd001.json").write_text(json.dumps(base))
                (folder / "optimization.json").write_text(json.dumps(study))
                with self.assertRaises(ValueError):
                    load_config(folder)

    def test_original_condition_study_order(self):
        path = PROJECT / "artifacts/operating_conditions/splits.json"
        self.assertEqual(engine_split("FD002", ordered=False), json.loads(path.read_text()))

    def test_raw_history_is_read_only(self):
        rows = load_development("FD001")
        with self.assertRaises(ValueError):
            rows[0, 0] = 99
        with self.assertRaises(ValueError):
            load_development("test_FD001")

    def test_checksum_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.data_loading.RAW", Path(tmp)):
            (Path(tmp) / "train_FD001.txt").write_text("wrong file")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                load_development.__wrapped__("FD001")

    def test_all_prepared_splits(self):
        for name in SPLITS:
            data = load_processed(name)
            self.assertEqual(data["X"].shape[1:], (BASE["window"], len(BASE["sensors"])))
        with self.assertRaises(ValueError):
            load_processed("test")

    def test_mislabeled_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = load_processed("validation")
            data["engine"][0] = engine_split("FD001")["train"][0]
            np.savez(Path(tmp) / "validation.npz", **data)
            with patch("src.data_loading.PROCESSED", Path(tmp)):
                with self.assertRaisesRegex(ValueError, "Unexpected engines"):
                    load_processed("validation")
