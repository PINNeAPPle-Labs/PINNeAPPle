"""Validation-only conditional sampling in the shared campaign."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import Mock, patch

from pinneapple_neural.auto_surrogate import Budget, _campaign, _proposal_source


def _run(sampler, *, ranges=None, count=6, rungs=(1, 3)):
    budget = Budget(max_trials=count, rungs=rungs, sampler=sampler)
    source = _proposal_source(
        ["a", "b"],
        ranges or {"a": {"width": ("int", (8, 64, "log"))}, "b": {"layers": [1, 2, 3]}},
        {"lr": ("float", (1e-4, 1e-2, "log"))}, seed=42,
        defaults=lambda _: {}, budget=budget,
    )
    calls = []

    def evaluate(name, settings, training, epochs, seed, remaining):
        calls.append((name, dict(settings), dict(training), epochs))
        assert set(settings) == ({"width"} if name == "a" else {"layers"})
        return training["lr"], object(), (), {"epochs_run": epochs}

    return _campaign(source, evaluate, budget=budget, seeds=(0, 1), rejected={}), calls


class SamplingTests(unittest.TestCase):
    def test_random_ranges_conditional_reproducible_and_rung_only(self):
        result, calls = _run("random")
        other, other_calls = _run("random")
        self.assertEqual(calls, other_calls)
        self.assertEqual(result.metadata["sampler_used"], "random")
        self.assertEqual(other.best.score, result.best.score)
        first = [t for t in result.trials if t.epochs == 1]
        self.assertEqual([t.architecture for t in first], ["a", "b"] * 3)
        self.assertEqual(len(first), 6)
        self.assertTrue(all(1e-4 <= t.training["lr"] <= 1e-2 for t in first))
        self.assertTrue(all(8 <= t.settings["width"] <= 64 for t in first if t.architecture == "a"))
        promoted = [t for t in result.trials if t.epochs == 3]
        self.assertEqual(len(promoted), 2)
        self.assertTrue(all(t.config_id in {p.config_id for p in first} for t in promoted))
        self.assertEqual(result.best.epochs, 3)

    def test_missing_optuna_fallback_never_claims_tpe(self):
        with patch.dict(sys.modules, {"optuna": None}):
            result, _ = _run("tpe")
        self.assertEqual(result.metadata["sampler_requested"], "tpe")
        self.assertEqual(result.metadata["sampler_used"], "random")
        self.assertTrue(result.metadata["sampler_fallback"])

    def test_nested_categorical_options_and_deduplication(self):
        budget = Budget(max_trials=8, sampler="random")
        source = _proposal_source(["a"], {"a": {"hidden": [[8, 8], [16, 16]]}}, {},
                                  seed=5, defaults=lambda _: {}, budget=budget)
        result = _campaign(source, lambda *a: (1., object(), (), {}), budget=budget, seeds=(0,), rejected={})
        self.assertEqual(len(result.trials), 2)
        self.assertEqual({tuple(t.settings["hidden"]) for t in result.trials}, {(8, 8), (16, 16)})
        self.assertGreater(result.metadata["sampler_duplicate_proposals"], 0)

    def test_log_integer_fallback_uses_log_space(self):
        from pinneapple_neural.trainer.adaptive_sweep import _suggest_random

        rng = Mock()
        rng.uniform.side_effect = lambda low, high: (low + high) / 2
        self.assertEqual(_suggest_random(rng, "width", ("int", (1, 100, "log"))), 10)
        rng.randint.assert_not_called()

    def test_invalid_ranges_and_grid_refusal(self):
        for value in [("float", (0., 1., "log")), ("int", (2.5, 4)), ("float", (2., 1.))]:
            with self.assertRaises(ValueError):
                _proposal_source(["a"], {"a": {"x": value}}, {}, seed=0,
                                 defaults=lambda _: {}, budget=Budget(sampler="random"))
        source = _proposal_source(["a"], {"a": {"x": ("float", (1., 2.))}}, {},
                                  seed=0, defaults=lambda _: {}, budget=Budget())
        with self.assertRaisesRegex(ValueError, "ParamSpec ranges require"):
            next(source)

    def test_optuna_integration_when_installed(self):
        try:
            import optuna  # noqa: F401
        except ImportError:
            self.skipTest("optional Optuna not installed")
        result, calls = _run("tpe", count=24)
        self.assertEqual(result.metadata["sampler_used"], "tpe")
        self.assertFalse(result.metadata["sampler_fallback"])
        self.assertEqual(len([t for t in result.trials if t.epochs == 1]), 24)
        self.assertTrue(calls)


if __name__ == "__main__":
    unittest.main()
