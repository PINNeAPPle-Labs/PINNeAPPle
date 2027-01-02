import unittest

import numpy as np

import pinneapple as pp
from pinneapple_analysis.ask_chaos import _flow
from pinneapple_veriphysics.critical_events import record_dynamics
from pinneapple_veriphysics.ledger import EvidenceLedger


class ChaosTests(unittest.TestCase):
    def test_jacobians(self):
        x = np.array([1., -2., 3.])
        for name, p in [("lorenz", 28), ("rossler", 5.7)]:
            numeric = np.column_stack([(_flow(name, p, x+h)[0] - _flow(name, p, x-h)[0])/2e-6
                                       for h in np.eye(3)*1e-6])
            np.testing.assert_allclose(numeric, _flow(name, p, x)[1], atol=1e-8)

    def test_stable(self):
        a = pp.ask("lorenz rho=0.5 t=10")
        expected = np.linalg.eigvals([[-10, 10, 0], [.5, -1, 0], [0, 0, -8/3]])
        np.testing.assert_allclose(sorted(a["spectrum"]), sorted(expected), atol=1e-5)

    def test_lorenz(self):
        a = pp.ask("lorenz rho=28 t=60")
        self.assertGreater(a["result"], .4)
        self.assertAlmostEqual(sum(a["spectrum"]), -41/3, places=6)
        self.assertEqual(np.shape(a["trajectory"]), (2401, 3))
        np.testing.assert_allclose(a["qr_history"][-1], a["spectrum"])

    def test_rossler(self):
        e = record_dynamics(EvidenceLedger(), "Rössler c=5.7 t=60")
        self.assertTrue(e.valid and e.passed)
        self.assertEqual(len(e.outputs["qr_history"]), 240)

    def test_scan(self):
        a = pp.ask("bifurcação logística")
        self.assertEqual(np.shape(a["bifurcation"]), (601, 64))
        self.assertEqual(len(set(np.round(a["bifurcation"][280], 7))), 2)
        self.assertAlmostEqual(a["bifurcation"][0][-1], .6)

    def test_limits(self):
        for q in ["lorenz rho=50 t=20", "rossler c=3 t=30", "lorenz rho=1 t=2000"]:
            with self.assertRaises(ValueError):
                pp.ask(q)
