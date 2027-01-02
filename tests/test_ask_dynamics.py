import json
import unittest

import numpy as np

import pinneapple as pp
from pinneapple_veriphysics.critical_events import record_dynamics
from pinneapple_veriphysics.ledger import EvidenceLedger


class TestDynamics(unittest.TestCase):
    def test_rotation(self):
        a = pp.ask("sistema [[0,1],[-1,0]]; x0=[1,0]; t=6.28")
        p = a["plot"]
        np.testing.assert_allclose(p["y"], np.cos(p["x"]), atol=2e-9)
        np.testing.assert_allclose(p["second"], -np.sin(p["x"]), atol=2e-9)
        self.assertEqual(a["numerical_status"], "PASS")

    def test_jordan(self):
        a = pp.ask("system [[0,1],[0,0]]; x0=[2,3]; t=4")
        self.assertAlmostEqual(a["plot"]["y"][-1], 14)

    def test_convergence(self):
        a = pp.ask("calor alpha=0.01 t=1")
        errors = np.array(a["refinement_errors"])
        np.testing.assert_allclose(errors[:-1]/errors[1:], 4, rtol=.02)
        self.assertEqual(a["plot"]["y"][0], 0)
        self.assertEqual(a["plot"]["y"][-1], 0)
        self.assertAlmostEqual(a["result"], np.exp(-.01*np.pi**2)-.25*np.exp(-.09*np.pi**2), delta=5e-5)

    def test_rabi(self):
        for omega, delta, expected in [(2, 0, 1), (0, 1, 0), (3, 4, .36)]:
            end = np.pi / np.hypot(omega, delta)
            a = pp.ask(f"rabi omega={omega} delta={delta} t={end}")
            self.assertAlmostEqual(a["result"], expected, places=8)
            self.assertEqual(a["numerical_status"], "PASS")
            json.dumps(a, allow_nan=False)

    def test_ledger(self):
        ledger = EvidenceLedger()
        entry = record_dynamics(ledger, "heat alpha=0.01 t=1")
        self.assertTrue(entry.valid and entry.passed)
        entry.outputs["checks"].clear()
        self.assertFalse(entry.valid)
        with self.assertRaises(ValueError):
            record_dynamics(ledger, "det [[2]]")

    def test_domain(self):
        for q in ("system [[1]]; x0=[1,2]; t=1", "heat alpha=-1 t=2",
                  "system [[true,1],[0,1]]; x0=[0,1]; t=2", "rabi omega=0 delta=0 t=1",
                  "rabi omega=100 delta=1 t=10", "heat alpha=1e999 t=1"):
            with self.subTest(q=q), self.assertRaises(ValueError):
                pp.ask(q)
