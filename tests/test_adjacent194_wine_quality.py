"""Public identity and checksum controls for UCI 186."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.industrial.wine_quality_contract.run import group_split
from pinneapple_data.datasets import dataset_ids, dataset_info, load_dataset


class TestWineQuality(unittest.TestCase):
    def test_identity(self):
        self.assertIn("wine_quality", dataset_ids())
        info = dataset_info("wine_quality")
        self.assertEqual(info.license, "CC-BY-4.0")
        self.assertEqual(info.category, "regression")
        self.assertNotEqual(info.fields, dataset_info("sklearn_wine").fields)

    def test_bad_variant_and_checksum(self):
        with self.assertRaises(ValueError):
            load_dataset("wine_quality", variant="wrong")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            p.write_bytes(b"not official data")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_dataset("wine_quality", path=p)

    @unittest.skipUnless(
        os.getenv("PINNEAPPLE_TEST_UCI186"), "official UCI archive not supplied"
    )
    def test_official_source_and_groups(self):
        for variant, n in (("red", 1599), ("white", 4898)):
            d = load_dataset(
                "wine_quality",
                variant=variant,
                path=os.environ["PINNEAPPLE_TEST_UCI186"],
            )
            self.assertEqual(d["X"].shape, (n, 11))
            self.assertEqual(d["y"].shape, (n, 1))
            np.testing.assert_array_equal(
                d["X"], np.column_stack([d[k] for k in d["feature_names"]])
            )
            np.testing.assert_array_equal(d["quality"], d["y"][:, 0])
            groups, parts = group_split(d["X"])
            self.assertEqual(sum(map(len, parts)), n)
            self.assertEqual(len(set(groups[parts[0]]) & set(groups[parts[2]])), 0)
            self.assertEqual(len(set(groups[parts[0]]) & set(groups[parts[1]])), 0)
            self.assertEqual(len(set(groups[parts[1]]) & set(groups[parts[2]])), 0)
