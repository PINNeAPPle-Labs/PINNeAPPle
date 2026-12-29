import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.schema import load
from pinneapple_data.schema.ppf_run import run_ppf_series


class TestSeries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "result"
        self.mesh = Mesh(points=np.eye(3), blocks=[CellBlock("triangle", np.array([[0, 1, 2]]))])
        self.session = Mock()
        self.session.is_running.return_value = False
        self.session.finished.side_effect = [False, True]
        self.session.get.saved.return_value = []
        self.session.get.vertex.side_effect = lambda n=None: (
            None if n is None else (np.eye(3)[[2, 0, 1]] * n, n)
        )
        module = Mock()
        module.kept_vertex_order.return_value = {"sheet": [1, 2, 0]}
        self.mapping = module.kept_vertex_order
        patcher = patch.dict("sys.modules", {"frontend._session_": module})
        patcher.start()
        self.addCleanup(patcher.stop)

    def export(self, frames=(1, 2), execute=True):
        return run_ppf_series(self.session, self.mesh, frames, self.dest, object_name="sheet",
                              length_unit="m", license="CC0-1.0", sphere=(0, 0, 0, 1),
                              pinned_nodes=[0], execute=execute)

    def test_run(self):
        rows = json.loads(self.export().read_text())["frames"]
        self.session.start.assert_called_once_with(force=False, blocking=True)
        self.assertEqual([r["min_nodal_gap"] for r in rows], [0, 1])
        self.assertEqual([r["max_pin_drift"] for r in rows], [0, 1])
        b = load(self.dest / rows[1]["path"])
        self.assertEqual(b.digest(), rows[1]["digest"])
        np.testing.assert_array_equal(b.field_array("DISP"), np.eye(3))

    def test_existing_run(self):
        self.session.finished.side_effect = [True]
        self.export(execute=False)
        self.session.start.assert_not_called()
        with self.assertRaises(FileExistsError):
            self.export()

    def test_missing_frame_rolls_back(self):
        self.session.get.vertex.side_effect = [None, (np.eye(3), 1), None]
        with self.assertRaises(FileNotFoundError):
            self.export()
        self.assertFalse(self.dest.exists())

    def test_missing_map(self):
        self.mapping.return_value = None
        with self.assertRaisesRegex(ValueError, "vertex map"):
            self.export()

    def test_no_resume(self):
        self.session.get.saved.return_value = [1]
        with self.assertRaises(RuntimeError):
            self.export()
        self.session.start.assert_not_called()

    def test_unfinished(self):
        self.session.finished.side_effect = [False, False]
        with self.assertRaises(RuntimeError):
            self.export()
        self.assertFalse(self.dest.exists())

    def test_preflight(self):
        for frames in ([], [1, 1], [2, 1], [-1], [True]):
            with self.assertRaises(ValueError):
                self.export(frames)
        self.session.start.assert_not_called()

    def test_graph_input(self):
        from pinneapple_data.schema.ppf_graph import trajectory

        index = self.export((1, 2, 3))
        points, blocks, u = trajectory(index)
        self.assertEqual(blocks[0][0], "triangle")
        np.testing.assert_array_equal(u[-1], 2 * points)
        rows = json.loads(index.read_text())
        rows["frames"][1]["digest"] = "wrong"
        index.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "digest"):
            trajectory(index)
