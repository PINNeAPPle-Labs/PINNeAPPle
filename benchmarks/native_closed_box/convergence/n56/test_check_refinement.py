"""Synthetic tests of the adjacent-pair scoring operation; no solver calls."""

import runpy
import unittest
from pathlib import Path

import numpy as np

PAIR = runpy.run_path(str(Path(__file__).with_name("check_refinement.py")))["adjacent_pair"]


def fixture(n, velocity):
    coordinates = np.stack(
        np.meshgrid(*[(np.arange(k) + 0.5) / n for k in (n, n, 2 * n)], indexing="ij"),
        axis=-1,
    )
    return {
        "coordinates": coordinates,
        "time": np.arange(0.0, 13.0, 2.0),
        "velocity": np.full((7, n, n, 2 * n, 3), velocity, dtype=float),
    }


class TestAdjacentPair(unittest.TestCase):
    def test_constant_equal_and_scaled_fields(self):
        coarse, fine = fixture(4, 2.0), fixture(6, 2.0)
        a, b = np.array([2.0, 2.0]), np.array([2.0, 2.0])
        for value in PAIR(coarse, fine, a, b).values():
            self.assertAlmostEqual(value, 0.0)
        fine["velocity"] *= 2
        report = PAIR(coarse, fine, a, 2 * b)
        for value in report.values():
            self.assertAlmostEqual(value, 0.5)

    def test_missing_time_and_undefined_denominators_refuse(self):
        coarse, fine = fixture(4, 2.0), fixture(6, 0.0)
        a, b = np.array([2.0]), np.array([0.0])
        with self.assertRaisesRegex(ValueError, "Undefined"):
            PAIR(coarse, fine, a, b)
        fine["time"] = np.arange(7.0)
        with self.assertRaisesRegex(ValueError, "Missing"):
            PAIR(coarse, fine, a, b)


if __name__ == "__main__":
    unittest.main()
