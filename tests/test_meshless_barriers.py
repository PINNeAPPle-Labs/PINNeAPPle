"""Trace accuracy and barrier contact regressions."""

import unittest

import numpy as np

from pinneapple_simulation.meshless.ldd import ldd
from pinneapple_simulation.numerical_solvers.barrier_sph import (
    BOX, DX, barriers, contact, faces, release,
)


class TestBarriers(unittest.TestCase):
    def test_quadratic_trace(self):
        for d in (2, 3):
            m = 11
            x = np.indices((m,)*d).reshape(d, -1).T.astype(float)
            edge = ((x == 0) | (x == m-1)).any(axis=1)
            x[~edge] += np.random.default_rng(21).uniform(-0.28, 0.28, x[~edge].shape)
            x /= m-1
            k = np.arange(1, d+1)
            f = np.sin(x @ k)
            exact = -(k @ k)*f
            old = ldd(x, 3.2/(m-1), surface=edge, method="trace_radial")
            op = ldd(x, 3.2/(m-1), surface=edge, method="trace")
            self.assertLess(np.linalg.norm(op.lap @ f-exact), np.linalg.norm(old.lap @ f-exact))
            for i in range(d):
                for j in range(i, d):
                    np.testing.assert_allclose(op.lap @ (x[:, i]*x[:, j]),
                                               2*int(i == j), atol=1e-9, rtol=0)

    def test_deficient(self):
        x = np.indices((5, 5)).reshape(2, -1).T
        with self.assertRaisesRegex(ValueError, "degenerate trace normalization"):
            ldd(x, 1.5, method="trace")

    def test_faces(self):
        for poly, height in barriers():
            n, b = faces(poly, height)
            mid = (poly + np.roll(poly, -1, axis=0))/2
            x = np.vstack((np.column_stack((mid, np.full(len(mid), height/2))),
                           np.r_[poly.mean(axis=0), height]))
            v = -n.copy()
            contact(x, v, (n, b), DX/2)
            np.testing.assert_allclose((x @ n.T-b).max(axis=1), DX/2, atol=1e-12)
            np.testing.assert_allclose(v, 0., atol=1e-12)

    def test_release(self):
        frames = list(release(steps=5, stride=3))
        self.assertEqual(len(frames), 3)
        _, x, v = frames[-1]
        self.assertEqual(x.shape, (2340, 3))
        self.assertTrue((x >= DX/2).all() and (x <= BOX-DX/2).all())
        self.assertTrue(np.isfinite(v).all())
        self.assertLess(v[:, 2].mean(), 0.)
