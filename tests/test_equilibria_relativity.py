import unittest

import numpy as np
import sympy as sp

from pinneapple_analysis.equilibria import continue_branch, equilibria, scalar_candidate
from pinneapple_analysis.relativity import connection_ricci, schwarzschild

x, m = sp.symbols("x m", real=True)
coords = sp.symbols("t r theta phi", real=True)


class TestBranches(unittest.TestCase):
    def test_multiple_roots(self):
        f = m*x - x**3
        roots = equilibria(f, x, m, 1)
        self.assertEqual([r.state for r in roots], [-1, 0, 1])
        self.assertEqual([r.stability for r in roots], ["stable", "unstable", "stable"])
        self.assertEqual(equilibria(f, x, m, 0)[0].multiplicity, 3)
        self.assertEqual(equilibria(m - x**2, x, m, -1), [])
        with self.assertRaises(ValueError):
            equilibria(m*x, x, m, 0)
        with self.assertRaises(ValueError):
            equilibria(f, x, m, 0.1)

    def test_normal_forms(self):
        for f, label in [(m - x**2, "saddle_node"), (m*x - x**2, "transcritical"),
                         (m*x - x**3, "supercritical_pitchfork"),
                         (m*x + x**3, "subcritical_pitchfork"),
                         (m*x - x**5, "unclassified"), (m**2 - x**2, "unclassified")]:
            self.assertEqual(scalar_candidate(f, x, m, 0, 0), label)

    def test_fold(self):
        branch = continue_branch(m - x**2, x, m, (-1, 1), step=0.05, steps=60)
        self.assertTrue(branch[-1, 0] > 0.9)
        self.assertLess(branch[:, 1].min(), 0.001)
        np.testing.assert_allclose(branch[:, 0]**2, branch[:, 1], rtol=0, atol=1e-10)
        with self.assertRaises(ValueError):
            continue_branch(m*x - x**3, x, m, (0, 0), step=0.1, steps=1)


class TestGravity(unittest.TestCase):
    def test_flat(self):
        gamma, ricci = connection_ricci(sp.diag(-1, 1, 1, 1), coords)
        self.assertEqual(gamma, sp.MutableDenseNDimArray.zeros(4, 4, 4))
        self.assertEqual(ricci, sp.zeros(4))

    def test_vacuum(self):
        g = schwarzschild(coords, m)
        gamma, ricci = connection_ricci(g, coords)
        self.assertEqual(ricci, sp.zeros(4))
        self.assertEqual(gamma[2, 1, 2], 1 / coords[1])

    def test_nonvacuum(self):
        # Exponentially expanding flat slicing with H=1.
        a = sp.exp(2 * coords[0])
        g = sp.diag(-1, a, a, a)
        self.assertEqual(connection_ricci(g, coords)[1], 3*g)

    def test_vacuum_plane_wave(self):
        # Brinkmann coordinates (u,v,x,y). Profile harmonic in x,y.
        u, _, a, b = coords
        profile = sp.cos(u) * (a**2 - b**2)
        metric = sp.Matrix([[profile, -1, 0, 0], [-1, 0, 0, 0],
                            [0, 0, 1, 0], [0, 0, 0, 1]])
        gamma, ricci = connection_ricci(metric, coords)
        self.assertEqual(ricci, sp.zeros(4))
        self.assertEqual(gamma[2, 0, 0], -a * sp.cos(u))


class TestPlanar(unittest.TestCase):
    def test_hopf_and_controls(self):
        from pinneapple_analysis.equilibria import planar_hopf_candidate

        self.assertTrue(planar_hopf_candidate([[m, -1], [1, m]], m, 0))
        self.assertFalse(planar_hopf_candidate([[m**2, -1], [1, m**2]], m, 0))
        self.assertFalse(planar_hopf_candidate([[m, 1], [1, m]], m, 0))
