import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from backend import inference, scenarios
from pipeline import main


class PipelineTests(unittest.TestCase):
    def command(self, *args, success=True):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(args)
        self.assertEqual(code, 0 if success else 1, err.getvalue())
        return json.loads(out.getvalue()) if success else err.getvalue()

    def test_model_listing_and_invalid_selection(self):
        options = self.command("list")
        self.assertIn("cnn_gru", options["FD001"])
        self.assertNotIn("quantile", options["FD002"])
        message = self.command("train", "--dataset", "FD002", "--model", "quantile", success=False)
        self.assertIn("FD002 supports", message)

    def test_compare_same_reference(self):
        rows = self.command("compare", "--dataset", "fd003", "--target", "full")
        self.assertEqual({row["target"] for row in rows}, {"full"})
        self.assertEqual(len({row["cycles"] for row in rows}), 1)
        self.assertEqual({row["model"] for row in rows}, {"hybrid", "hybrid_full"})

    def test_csv_matches_dashboard(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "sample.csv"
            for subset, name, variant in [("FD001", "quantile", "quantile"),
                                          ("FD002", "hybrid", "selected"),
                                          ("FD004", "hybrid_full", "full")]:
                model = inference.replay(subset, variant)
                lines = scenarios.sample(model).splitlines()
                for n in (1, len(lines)-1):
                    body = "\n".join(lines[:n+1]).encode()
                    source.write_bytes(body)
                    expected = scenarios.upload(model, body)["history"][-1]
                    report = self.command("predict", "--dataset", subset, "--model", name,
                                          "--input", str(source))
                    self.assertAlmostEqual(report["remaining_cycles"], expected[1], delta=.0001)
                    self.assertEqual(report["cycle"], n)
                    self.assertEqual("interval_90" in report, variant == "quantile")
            source.write_text("wrong,columns")
            self.assertIn("sample headers", self.command("predict", "--model", "lstm",
                          "--input", str(source), success=False))

    def test_run_reload_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            new = Path(folder) / "custom"
            args = ("--model", "gru", "--epochs", "1", "--output", str(new))
            result = self.command("run", *args)
            restored = self.command("evaluate", "--model", "gru", "--checkpoint", result["checkpoint"])
            self.assertEqual(result["validation"], restored)
            self.assertAlmostEqual(result["score"], restored["RMSE"])
            self.assertEqual(json.loads((new / "evaluation.json").read_text()), restored)
            with patch("src.workflows.fit_model") as train:
                self.assertIn("Already exists", self.command("train", *args, success=False))
                train.assert_not_called()
