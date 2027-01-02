import unittest

import numpy as np

import pinneapple as pp
from pinneapple_veriphysics.critical_events import record_dynamics
from pinneapple_veriphysics.ledger import EvidenceLedger


class FieldTests(unittest.TestCase):
    def test_string(self):
        a = pp.ask("wave 1d c=2 t=0.5")
        np.testing.assert_allclose(a["plot"]["y"], -np.sin(np.pi*np.linspace(0, 1, 129)), atol=1e-8)

    def test_membrane(self):
        a = pp.ask("onda 2d c=1 t=0.25")
        mode = np.sin(np.pi*np.linspace(0, 1, 129))
        ref = np.outer(mode, mode)*np.cos(np.pi*np.sqrt(2)/4)
        np.testing.assert_allclose(a["field"], ref, atol=3e-5)
        self.assertEqual(a["field"][64], a["plot"]["y"])

    def test_box(self):
        entry = record_dynamics(EvidenceLedger(), "Schrödinger t=0.1")
        self.assertTrue(entry.passed and entry.valid)
        a = entry.outputs
        self.assertAlmostEqual(sum(a["plot"]["y"])/256, 1, places=11)
        expected = 0.5 - 16/(9*np.pi**2)*np.cos(1.5*np.pi**2*.1)
        self.assertAlmostEqual(a["result"], expected, delta=2e-5)

    def test_burgers(self):
        a = pp.ask("burgers nu=0.1 t=1")
        self.assertLess(abs(np.mean(a["plot"]["y"])), 1e-12)
        np.testing.assert_allclose(a["plot"]["y"], a["plot"]["second"], atol=6e-6)

    def test_limits(self):
        for q in ["wave 2d c=0 t=1", "onda 1d c=10 t=10", "schrodinger t=-1",
                  "burgers nu=0 t=1", "burgers nu=0.1 t=1e999"]:
            with self.assertRaises(ValueError):
                pp.ask(q)
