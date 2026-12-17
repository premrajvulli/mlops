import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from risk.api import create_app
from risk.data import sample, split
from risk.model import acceptable, train
from risk.monitor import shifts
from risk.release import load, promote
from risk.train import run


class Tests(unittest.TestCase):
    def test_validation(self):
        x, y = sample()
        x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            split(x, y)

    def test_train_only_scaling(self):
        x, y = sample()
        model, _ = train(x, y)
        self.assertEqual(model["mean"], x[:1800].mean(axis=0).tolist())

    def test_drift(self):
        model, _ = train(*sample())
        self.assertEqual(shifts(model, sample(seed=100)[0]), {})
        self.assertIn("changed_files", shifts(model, sample(seed=100, shift=True)[0]))

    def test_gate(self):
        self.assertFalse(
            acceptable(
                {"candidate": {"recall": 0.4, "cost": 10}, "baseline": {"cost": 100}}
            )
        )

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, result = run(root, 42)
            self.assertTrue(result["eligible"])
            self.assertTrue(list((root / "artifacts").rglob("model.json")))
            promote(root, first)
            with self.assertRaises(ValueError):
                promote(root)
            api = TestClient(create_app(root))
            self.assertEqual(api.get("/health").json()["run_id"], first)
            row = {
                "changed_files": 18,
                "recent_failures": 1,
                "uncovered_pct": 20.0,
                "config_changed": True,
            }
            self.assertEqual(api.post("/predict", json=row).status_code, 200)
            row["uncovered_pct"] = 105
            self.assertEqual(api.post("/predict", json=row).status_code, 422)
            second, _ = run(root, 43)
            promote(root, second)
            self.assertEqual(load(root)["run_id"], second)
            self.assertEqual(promote(root), first)
            path = root / second / "evaluation.json"
            data = json.loads(path.read_text())
            data["candidate"]["recall"] = 0.1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                promote(root, second)
            self.assertEqual(load(root)["run_id"], first)
