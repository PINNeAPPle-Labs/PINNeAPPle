"""Campaign scheduling and field protocol invariants independent of training hardware."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pinneapple_arena.fieldbench.protocol import FieldDataset, FieldSample
from pinneapple_arena.fieldbench.tuning import _train_scale, field_metrics, validate_splits
from pinneapple_neural.auto_surrogate import Budget, _campaign, _candidates


class CampaignTests(unittest.TestCase):
    def test_round_robin_and_reproducible_search(self):
        def candidates():
            return list(_candidates(["a", "b"], {"a": {"width": [16, 32, 64]}, "b": {"depth": [1, 2]}},
                                    {"lr": [0.001, 0.01]}, seed=42, defaults=lambda _: ({},)))
        a = candidates()
        self.assertEqual(a, candidates())
        self.assertEqual([r[0] for r in a[:4]], ["a", "b", "a", "b"])
        self.assertEqual(len(a), 10)

    def test_halving_and_seed_means_and_failures(self):
        calls = []

        def evaluate(name, settings, training, epochs, seed, left):
            calls.append((name, settings["i"], epochs, seed))
            if name == "a" and settings["i"] == 1:
                raise RuntimeError("broken setting")
            # Highest budget winner is intentionally different from lowest score overall.
            score = 0.01 if epochs == 2 and name == "b" else 1 + settings["i"] + seed / 10
            return score, (name, seed), [], {"epochs_run": epochs}

        candidates = [(name, {"i": i}, {}) for i in range(2) for name in ("a", "b")]
        result = _campaign(candidates, evaluate, budget=Budget(max_trials=4, rungs=(2, 10), reduction_factor=2),
                           seeds=(0, 1), rejected={})
        self.assertEqual(result.best.epochs, 10)
        self.assertEqual(len(result.best.seed_scores), 2)
        self.assertTrue(any(t.status == "failed" for t in result.trials))
        self.assertGreater(result.best.score, 0.01)
        self.assertEqual(result.best_model[1], 0)
        self.assertEqual(len([t for t in result.trials if t.epochs == 10]), 2)
        with tempfile.TemporaryDirectory() as folder:
            report = json.loads(result.save_report(Path(folder) / "campaign.json").read_text())
            self.assertEqual(report["best"]["epochs"], 10)
            self.assertIsNone(next(t for t in report["trials"] if t["status"] == "failed")["score"])

    def test_nonfinite_and_timed_out_are_not_winners(self):
        def evaluate(*args):
            return float("nan"), None, [], {}

        result = _campaign([("a", {}, {})], evaluate, budget=Budget(), seeds=(0,), rejected={})
        self.assertIsNone(result.best)
        self.assertEqual(result.trials[0].status, "failed")
        result = _campaign([("a", {}, {})], lambda *args: (0.1, object(), [], {
            "budget_hit": True, "epochs_run": 1}), budget=Budget(epochs_per_trial=10), seeds=(0,), rejected={})
        self.assertIsNone(result.best)
        self.assertEqual(result.stopped_by, "seconds")

    def test_explicit_evaluation_can_be_attached_to_campaign_report(self):
        class Model:
            def evaluate(self, data):
                return {"loss": float(data)}

        result = _campaign([("a", {}, {})], lambda *args: (0.5, Model(), (), {}),
                           budget=Budget(max_trials=1), seeds=(0,), rejected={})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evaluation.json"
            self.assertEqual(result.evaluate(0.75, report_path=path)["loss"], 0.75)
            report = json.loads(path.read_text())
            self.assertEqual(report["frozen_winner_evaluation"]["loss"], 0.75)
            self.assertEqual(report["best"]["score"], 0.5)

    def test_seconds_budget_prevents_starting_another_fit(self):
        def never(*args):
            self.fail("time budget had already expired")
        result = _campaign([("a", {}, {})], never, budget=Budget(max_seconds=1e-12), seeds=(0,), rejected={})
        self.assertEqual(result.stopped_by, "seconds")
        self.assertEqual(result.trials, ())


class FieldProtocolTests(unittest.TestCase):
    def dataset(self, leak=False, group=False):
        samples = [
            FieldSample(str(i), np.array([[0., 0., i], [1., 0., i]]), np.full((2, 2), [1., 1e6]),
                        meta={"geometry_id": "same" if group and i < 2 else str(i)})
            for i in range(3)
        ]
        if leak:
            samples[1].points = samples[0].points[::-1].copy()
        return FieldDataset("synthetic", samples, {"train": ["0"], "val": ["1"], "test": ["2"]})

    def test_split_rejects_duplicate_geometry_even_reordered_and_grouped(self):
        self.assertEqual(validate_splits(self.dataset())["sizes"]["val"], 1)
        for data in [self.dataset(leak=True), self.dataset(group=True)]:
            with self.assertRaisesRegex(ValueError, "geometry leakage"):
                validate_splits(data)
            self.assertEqual(validate_splits(data, split_by="case")["split_by"], "case")
        data = self.dataset()
        data.splits["test"] = ["1"]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            validate_splits(data)

    def test_metric_weights_units_and_geometries_not_node_count(self):
        data = self.dataset()
        _, scale = _train_scale(data, ["0"])
        data["2"].values[:] = 1e20  # test must not change training scales
        np.testing.assert_array_equal(_train_scale(data, ["0"])[1], scale)
        truths = [np.tile([1., 1e6], (2, 1)), np.tile([1., 1e6], (100, 1))]
        preds = [truths[0] + [1., 0.], truths[1] + [0., 1e6]]
        metrics = field_metrics(preds, truths, scale)
        self.assertAlmostEqual(metrics["normalized_rmse"], 0.5)
        np.testing.assert_allclose(metrics["per_channel"], [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
