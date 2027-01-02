import unittest

import trimesh

from audit import audit, inspect


class AuditTests(unittest.TestCase):
    def test_catalog(self):
        report = audit()
        self.assertEqual(len(report["assets"]), 12)
        self.assertFalse(report["simulation_ready"])
        self.assertTrue(report["families"]["Raptor"]["identical_geometry"])
        self.assertFalse(report["families"]["Gen"]["identical_geometry"])

    def test_open_mesh(self):
        mesh = trimesh.creation.box()
        mesh.update_faces(range(10))
        stats, _ = inspect(mesh.scene(), False)
        self.assertEqual(stats["open_or_nonmanifold"], 1)

    def test_empty(self):
        with self.assertRaises(ValueError):
            inspect(trimesh.Scene(), False)

    def test_transform(self):
        scene = trimesh.creation.box().scene()
        _, before = inspect(scene, True)
        scene.apply_translation([1, 0, 0])
        self.assertNotEqual(before, inspect(scene, True)[1])
