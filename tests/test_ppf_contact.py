import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.schema import load, run_gates
from pinneapple_data.schema.ppf import bundle_from_ppf


class TestPPF(unittest.TestCase):
    def setUp(self):
        self.reader = Mock()
        self.mesh = Mesh(points=np.eye(3), blocks=[CellBlock("triangle", np.array([[0, 1, 2]]))])
        self.xyz = np.array([[5, 5, 5], [0, 1, 0], [0, 0, 1], [2, 0, 0]], dtype=np.float32)
        self.reader.vertex.return_value = self.xyz, 7

    def read(self, ids=(3, 1, 2)):
        return bundle_from_ppf(self.reader, 7, self.mesh, vertex_ids=ids,
                               length_unit="mm", license="CC0-1.0")

    def test_remapped_subset(self):
        bundle = self.read()
        self.reader.vertex.assert_called_once_with(7)
        np.testing.assert_array_equal(bundle.field_array("DISP"), np.diag([1, 0, 0]))
        np.testing.assert_array_equal(bundle.array("mesh:nodes"), np.eye(3))

    def test_bad_mapping(self):
        for ids in ((1, 1, 2), (-1, 1, 2), (4, 1, 2), (1, 2), (0.5, 1, 2)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.read(ids)

    def test_missing(self):
        self.reader.vertex.return_value = None
        with self.assertRaises(FileNotFoundError):
            self.read()

    def test_bad_frame(self):
        for result in ((self.xyz, 8), (self.xyz[:, :2], 7), (self.xyz * np.nan, 7)):
            self.reader.vertex.return_value = result
            with self.assertRaises(ValueError):
                self.read()

    def test_invalid_connectivity(self):
        self.mesh.blocks[0].conn[0, 2] = 3
        with self.assertRaises(ValueError):
            self.read()

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            self.read().save(root)
            bundle = load(root)
            self.assertEqual(bundle.manifest.geometry.units, "mm")
            report = run_gates(bundle, gates=["integrity", "units"])
            self.assertTrue(all(check.passed for check in report.results))
            np.testing.assert_array_equal(bundle.field_array("DISP"), np.diag([1, 0, 0]))
