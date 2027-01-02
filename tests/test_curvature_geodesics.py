import unittest

import numpy as np
import sympy as sp

from pinneapple_analysis.relativity import curvature, geodesic, kerr, schwarzschild, tidal_strength

coords = sp.symbols("t r theta phi", real=True)
t, r, theta, phi = coords
m, a = sp.symbols("M a", positive=True)


class TestCurvature(unittest.TestCase):
    def test_schwarzschild(self):
        tensor, einstein, scalar = curvature(schwarzschild(coords, m), coords)
        self.assertEqual(einstein, sp.zeros(4))
        self.assertEqual(sp.simplify(scalar - 48*m**2/r**6), 0)
        self.assertEqual(sp.simplify(tensor[2, 3, 2, 3] - 2*m*sp.sin(theta)**2/r), 0)

    def test_de_sitter(self):
        g = sp.diag(-1, *([sp.exp(2*t)]*3))
        _, einstein, scalar = curvature(g, coords)
        self.assertEqual(einstein, -3*g)
        self.assertEqual(scalar, 24)

    def test_wave(self):
        g = sp.diag(0, 0, 1, 1)
        g[0, 1] = g[1, 0] = -1
        g[0, 0] = sp.cos(t)*(theta**2 - phi**2)
        tensor, _, scalar = curvature(g, coords)
        self.assertEqual(scalar, 0)
        self.assertEqual(tensor[2, 0, 2, 0], -sp.cos(t))

    def test_kerr(self):
        g = kerr(coords, m, a)
        self.assertEqual((g.subs(a, 0) - schwarzschild(coords, m)).applyfunc(sp.simplify), sp.zeros(4))
        self.assertEqual(sp.simplify(g.det() + (r**2+a**2*sp.cos(theta)**2)**2*sp.sin(theta)**2), 0)


class TestGeodesic(unittest.TestCase):
    def test_outgoing_light(self):
        grid = np.linspace(0, 10, 51)
        p, _, norms = geodesic(schwarzschild(coords, 1), coords, [0, 4, np.pi/2, 0],
                               [2, 1, 0, 0], grid, kind="null", domain=lambda q: q[1] > 2)
        np.testing.assert_allclose(p[:, 1], 4 + grid, atol=1e-8, rtol=0)
        np.testing.assert_allclose(p[:, 0], grid + 2*np.log1p(grid/2), atol=1e-8, rtol=0)
        np.testing.assert_allclose(norms, 0, atol=1e-8)

    def test_kerr_prograde(self):
        radius, spin = 8., 0.5
        omega = 1 / (radius**1.5 + spin)
        ut = (1 + spin/radius**1.5) / np.sqrt(1 - 3/radius + 2*spin/radius**1.5)
        grid = np.linspace(0, 2*np.pi/(ut*omega), 101)
        p, _, norms = geodesic(kerr(coords, 1, spin), coords, [0, radius, np.pi/2, 0],
                               [ut, 0, 0, ut*omega], grid, kind="timelike")
        np.testing.assert_allclose(p[:, 1], radius, atol=1e-8, rtol=0)
        self.assertAlmostEqual(p[-1, 3], 2*np.pi, places=8)
        np.testing.assert_allclose(norms, -1, atol=1e-9, rtol=0)

    def test_invalid(self):
        for speed in ([1e-15, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]):
            with self.assertRaises(ValueError):
                geodesic(sp.diag(-1, 1, 1, 1), coords, [0]*4, speed, [0, 1], kind="null")

    def test_tidal_pulse(self):
        # Central observer in a Brinkmann wave with a Gaussian profile.
        g = sp.diag(0, 0, 1, 1)
        g[0, 1] = g[1, 0] = -1
        g[0, 0] = sp.exp(-t**2)*(theta**2 - phi**2)
        tensor, _, scalar = curvature(g, coords)
        self.assertEqual(scalar, 0)
        grid = np.linspace(0, 6, 61)
        p, v, _ = geodesic(g, coords, [-3, 0, 0, 0], [1, 0.5, 0, 0], grid, kind="timelike")
        strength = tidal_strength(g, coords, tensor, p, v)
        np.testing.assert_allclose(strength, np.exp(-(grid-3)**2), atol=1e-12, rtol=0)
        self.assertEqual(np.argmax(strength), 30)
