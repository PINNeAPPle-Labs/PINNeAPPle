"""Local checks for the scalar benchmark; no data download."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from run import fit, predict, score, split_data


class BenchmarkTests(unittest.TestCase):
    def test_reload_all_model_types(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 7))
        y = .3 + .01*x[:,0]
        for family in ("mean", "ridge", "rbf"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as d:
                p = Path(d)/"model.npz"
                model = fit(x[:18], y[:18], x[18:23], y[18:23], family)
                np.savez(p, **model)
                with np.load(p, allow_pickle=False) as loaded:
                    np.testing.assert_array_equal(predict(model,x[23:]), predict(loaded,x[23:]))

    def test_reject_corrupted_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"geo_parameters_all.csv").write_text("not a published file")
            with self.assertRaisesRegex(ValueError, "checksum"):
                next(split_data(root))

    def test_accuracy_check_does_not_pass_bad_predictions(self):
        gates = {r["check_id"]: r["status"] for r in score(np.array([.1,.2]),np.array([.3,.4]))["gates"]}
        self.assertEqual(gates["benchmark_accuracy"],"failed")
        self.assertEqual(gates["flow_conservation"],"not run")


if __name__ == "__main__":
    unittest.main()
