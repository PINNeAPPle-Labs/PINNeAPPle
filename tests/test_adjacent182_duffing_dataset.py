"""Public dataset registry tests for the new mathematical generator."""

import unittest

import numpy as np

from benchmarks.industrial.duffing_dataset_contract.run import energy, reference, relative
from pinneapple_data.datasets import dataset_ids, dataset_info, load_dataset


class TestDuffingDataset(unittest.TestCase):
    def test_registry_and_schema(self):
        self.assertIn("duffing_oscillator", dataset_ids("timeseries"))
        self.assertEqual(dataset_info("duffing_oscillator").fields, ["t", "x", "v", "X"])
        d = load_dataset("duffing_oscillator")
        self.assertEqual(d["X"].shape, (2000, 2))
        np.testing.assert_array_equal(d["X"], np.column_stack((d["x"], d["v"])))
        np.testing.assert_array_equal(d["X"], load_dataset("duffing_oscillator")["X"])
        self.assertEqual(d["t"][0], 0.0)
        self.assertLess(d["t"][-1], 20.0)

    def test_harmonic_and_independent_reference(self):
        d = load_dataset("duffing_oscillator", beta=0.0, x0=0.7, v0=0.1)
        t = d["t"]
        exact = np.column_stack(
            (0.7 * np.cos(t) + 0.1 * np.sin(t), -0.7 * np.sin(t) + 0.1 * np.cos(t))
        )
        self.assertLess(relative(d["X"], exact), 1e-7)
        d = load_dataset("duffing_oscillator", beta=0.6, x0=0.8, v0=0.2)
        ref = reference(d["t"], 1.0, 0.6, 0.8, 0.2)
        self.assertLess(relative(d["X"], ref), 1e-7)
        e = energy(d["X"], 1.0, 0.6)
        self.assertLess(np.max(abs(e - e[0])) / e[0], 1e-7)

    def test_invalid_parameters(self):
        for value in (
            {"dt": 0.0},
            {"alpha": -1.0},
            {"beta": -1.0},
            {"x0": 2.0},
            {"T": float("nan")},
        ):
            with self.assertRaises(ValueError):
                load_dataset("duffing_oscillator", **value)
