"""Data-free regression checks for the published split and metric definitions."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from run import DEV_IDS, TEST_IDS, load, metrics


class ColdPlateProtocol(unittest.TestCase):
    def test_paper_ids_are_fixed_and_disjoint(self):
        self.assertEqual(list(DEV_IDS), list(range(1, 101)))
        self.assertEqual(list(TEST_IDS), list(range(1601, 2001)))
        self.assertFalse(set(DEV_IDS) & set(TEST_IDS))

    def test_metrics_use_kelvin_and_peak(self):
        y = np.array([[300., 310.], [400., 410.]])
        got = metrics(y, y + np.array([[0., 2.], [0., -4.]]))
        self.assertEqual(got["mae_k"], 1.5)
        self.assertEqual(got["rmse_k"], np.sqrt(5.))
        self.assertEqual(got["peak_mae_k"], 3.)

    def test_missing_inputs_stop_the_loader(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                load(Path(d), DEV_IDS)


if __name__ == "__main__":
    unittest.main()
