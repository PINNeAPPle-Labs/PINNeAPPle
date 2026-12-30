"""Manufactured operator checks and short CPU benchmark regressions."""

import unittest

import numpy as np

from pinneapple_simulation.meshless.ldd import ldd
from pinneapple_simulation.numerical_solvers.tank_sph import tank


class TestTank(unittest.TestCase):
    def test_normalizations(self):
        for dim in (2, 3):
            x = np.indices((6,)*dim).reshape(dim, -1).T.astype(float)
            edge = ((x == 0) | (x == 5)).any(axis=1)
            x[~edge] += np.random.default_rng(12).uniform(-0.15, 0.15, x[~edge].shape)
            for method in ("inversion", "trace"):
                op = ldd(x, 2.7, method=method)
                np.testing.assert_allclose(op.lap @ x, 0, atol=1e-10)
                np.testing.assert_allclose(op.lap @ (x*x).sum(axis=1), 2*dim, atol=1e-10, rtol=0)
                if method == "inversion":
                    np.testing.assert_allclose(op.lap @ (x*x), 2, atol=1e-10, rtol=0)

    def test_slip(self):
        for dim in (2, 3):
            x = np.indices((6,)*dim).reshape(dim, -1).T.astype(float)
            op = ldd(x, 2.5)
            fixed = (x == 0) | (x == 5)
            v = np.random.default_rng(8).normal(size=x.shape)
            u = op.hodge_walls(v, fixed)
            np.testing.assert_array_equal(u[fixed], 0)
            self.assertLess(np.linalg.norm(op.div(u)), 1e-5*np.linalg.norm(op.div(v)))
            self.assertLessEqual(np.linalg.norm(u), np.linalg.norm(v))

    def test_transient(self):
        for case in ("dam_break", "sloshing", "reservoir"):
            frames = list(tank(case, dx=0.05, steps=100, stride=25, project_every=50))
            self.assertEqual(len(frames), 5)
            for _, x, v in frames:
                self.assertEqual(x.shape, frames[0][1].shape)
                self.assertTrue(np.isfinite(v).all())
                self.assertTrue((x >= 0).all() and (x <= [1.6, 0.9]).all())
            self.assertLess(frames[-1][1][:, 1].mean(), frames[0][1][:, 1].mean())
