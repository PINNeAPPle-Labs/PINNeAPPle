import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pinneapple_design.geometry.blender_anything import load_scene, solve_scene


class SceneTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "solved.json"
        self.data = {
            "points": {"b": [1, 2, 3], "a": [0, 0, 0]},
            "stderr": {"a": [0, 0, 0], "b": [0.1, 0.2, 0.3]},
            "room": {"height": 300, "corners": [[0, 0], [400, 0], [400, 200], [0, 200]]},
        }

    def read(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return load_scene(self.path)

    def test_alignment(self):
        scene = self.read()
        self.assertEqual(scene.names, ("b", "a"))
        np.testing.assert_allclose(scene.stderr[0], [0.1, 0.2, 0.3])

    def test_shell(self):
        mesh = self.read().room_mesh(meters_per_unit=0.01)
        a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
        self.assertAlmostEqual(np.sum(a * np.cross(b, c)) / 6, 24)
        edges = Counter((u, v) for f in mesh.faces for u, v in zip(f, np.roll(f, -1)))
        for (u, v), count in edges.items():
            self.assertEqual((count, edges[v, u]), (1, 1))
        self.assertEqual(mesh.sample_surface(10).shape, (10, 3))

    def test_invalid_room(self):
        with self.assertRaises(ValueError):
            self.read().room_mesh(meters_per_unit=0)
        self.data["room"]["corners"].reverse()
        with self.assertRaises(ValueError):
            self.read().room_mesh(meters_per_unit=1)

    def test_bad_measurements(self):
        for bad in ([1, 2], [1, -1, 0], [0, 0, float("nan")]):
            self.data["stderr"]["a"] = bad
            with self.assertRaises(ValueError):
                self.read()

    def test_solver(self):
        self.read()
        script = self.path.parent / "skills/blender-anything/scripts/solve_scene.py"
        script.parent.mkdir(parents=True)
        script.write_text(
            "import shutil, sys\nshutil.copyfile(sys.argv[1], sys.argv[2])\nprint('report')\n",
            encoding="utf-8",
        )
        scene = solve_scene(self.path, checkout=self.path.parent)
        self.assertEqual(scene.report.strip(), "report")
