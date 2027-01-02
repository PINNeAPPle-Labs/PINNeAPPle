import unittest

import numpy as np

from pinneapple_analysis.critical_events import stability_crossings, stress_peak_trend
from pinneapple_veriphysics.critical_events import record_peak_refinement
from pinneapple_veriphysics.ledger import EvidenceLedger


class TestRefinement(unittest.TestCase):
    def test_pitchfork_origin_and_neutral_sample(self):
        # x' = mu*x - x**3 at x=0
        p = np.linspace(-1, 1, 9)
        event, = stability_crossings(p, p[:, None, None])
        self.assertEqual((event.left, event.right, event.mode, event.direction),
                         (-0.25, 0.25, "real", "loss"))

    def test_oscillatory_recovery(self):
        event, = stability_crossings([-1, 1], [[[1, -2], [2, 1]], [[-1, -2], [2, -1]]])
        self.assertEqual((event.mode, event.direction), ("oscillatory", "recovery"))

    def test_tangent_and_bad_input(self):
        self.assertFalse(stability_crossings([-1, 0, 1], [[[-1]], [[0]], [[-1]]]))
        with self.assertRaises(ValueError):
            stability_crossings([1, 1], [[[1]], [[-1]]])
        with self.assertRaises(ValueError):
            stress_peak_trend([1, 2, 3], [1, 2, 3], tolerance=0.05)

    def test_inverse_square_root(self):
        h = np.array([1, 0.5, 0.25, 0.125])
        r = stress_peak_trend(h, h ** -0.5, tolerance=0.05)
        self.assertAlmostEqual(r.exponent, 0.5)
        self.assertEqual(r.trend, "growing")
        self.assertFalse(r.within_tolerance)

    def test_ledger(self):
        ledger = EvidenceLedger()
        args = (ledger, "corner-A-von-Mises-MPa", [4, 2, 1])
        first = record_peak_refinement(*args, [80, 99, 100], tolerance=0.03)
        self.assertFalse(first.passed)
        second = record_peak_refinement(*args, [98, 99, 100], tolerance=0.03)
        self.assertTrue(second.passed)
        self.assertTrue(ledger.admits([second.check_id], inputs_sha256=second.inputs_sha256))
        self.assertFalse(ledger.admits([second.check_id], inputs_sha256=first.inputs_sha256))
        second.outputs["trend"] = "changed"
        self.assertFalse(second.valid)

    def test_antiplane_crack_and_smooth_control(self):
        # Along a crack face w(r, pi) = sqrt(r) for harmonic mode III
        # displacement w = sqrt(r) sin(theta/2). Use unit shear modulus.
        sizes = [1 / n for n in (16, 32, 64, 128)]
        for displacement, expected in [(np.sqrt, "growing"), (np.sin, "plateau")]:
            peaks = []
            for h in sizes:
                r = np.arange(round(1 / h) + 1) * h
                peaks.append(abs(np.diff(displacement(r)) / h).max())
            trend = stress_peak_trend(sizes, peaks, tolerance=0.01)
            self.assertEqual(trend.trend, expected)
