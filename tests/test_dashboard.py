import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend import app


class DashboardTests(unittest.TestCase):
    client = TestClient(app.app)

    def test_fleet_and_inference(self):
        self.assertEqual(len(self.client.get("/api/engines").json()["engines"]), 15)
        for fault, expected in [(0, 26.14), (4, 31.295)]:
            url = f"/api/engines/7?cycle=240&fault={fault}"
            result = self.client.get(url).json()
            self.assertEqual(len(result["history"]), 240)
            self.assertAlmostEqual(result["current"]["median"], expected, delta=.01)
            self.assertEqual(result["current"]["readings"].count(None), int(bool(fault)))
            scores = self.client.get(url.replace("7?", "7/explanation?")).json()
            self.assertEqual(len(scores), 14)
            if fault:
                self.assertEqual(scores[2], 0)

    def test_bounds(self):
        for url in ("8?cycle=1","7?cycle=260","7?cycle=0","7?cycle=150&fault=99"):
            self.assertIn(self.client.get("/api/engines/"+url).status_code, [404,422])

    def test_stream(self):
        with self.client.websocket_connect("/ws/telemetry?unit=7&cycle=258&speed=4") as ws:
            self.assertEqual(ws.receive_json()["cycle"], 259)

    def test_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app,"DB",Path(tmp)/"test.sqlite3"):
            self.client.post("/api/reports?unit=7&cycle=240")
            self.assertEqual(self.client.get("/api/reports").json()[0]["unit"],7)
        csv = self.client.get("/api/export?unit=7&cycle=20").text
        self.assertEqual(len(csv.splitlines()),21)
        self.assertAlmostEqual(self.client.get("/api/models/metrics").json()["LSTM"]["MAE"],8.29,places=2)

    def test_experiment_fleets(self):
        import csv
        import numpy as np
        from backend import inference as ai
        for study, kind in [("seeds", "selected"), ("targets", "full")]:
            with (ai.EXPERIMENTS / f"{study}.csv").open() as f:
                records = [r for r in csv.DictReader(f) if r["run"] == kind and r["seed"] == "42"]
            self.assertEqual(len(records), 4)
            for row in records:
                dataset = row["subset"]
                model = ai.replay(dataset, kind)
                errors = []
                for unit, (x, _) in model.data.items():
                    forecast = model.trajectory(unit)
                    self.assertIsNone(forecast[0][0])
                    errors.extend(p[1] - (len(x) - i - 1) for i,p in enumerate(forecast))
                self.assertAlmostEqual(np.sqrt(np.mean(np.square(errors))), float(row["rmse"]), places=3)

    def test_fault_history_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(app,"DB",Path(tmp)/"test.sqlite3"):
            query = "dataset=FD004&variant=full"
            fleet = self.client.get("/api/engines?"+query).json()
            self.assertEqual(len(fleet["engines"]), 37)
            unit = fleet["engines"][0]["unit"]
            query += f"&cycle=50&fault=-3"
            result = self.client.get(f"/api/engines/{unit}?"+query).json()
            self.assertEqual(len(result["readings"]),50)
            self.assertEqual(result["readings"][-1], [None]*14)
            self.client.post(f"/api/reports?unit={unit}&"+query)
            self.assertEqual(self.client.get("/api/reports").json()[0]["variant"], "full")
            self.assertIn("FD004",self.client.get(f"/api/export?unit={unit}&"+query).text)
        self.assertEqual(self.client.get("/api/engines?dataset=FD002&variant=quantile").status_code,422)
        self.assertEqual(self.client.get("/api/research/unknown").status_code,404)
        self.assertIn("attachment",self.client.get("/api/research/seeds").headers["content-disposition"])
