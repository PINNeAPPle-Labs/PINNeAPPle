"""Run with python -m unittest discover -s tests -p test_meshless_integrated.py."""

import unittest

import numpy as np
from scipy.sparse.linalg import spsolve

from pinneapple_simulation.meshless.integrated import Plane, assemble_poisson


def cloud(m, jitter=0):
    x = (np.indices((m, m)).reshape(2, -1).T + 0.5) / m
    return x + np.random.default_rng(42).uniform(-0.5, 0.5, x.shape) * jitter / m


def square():
    return [Plane(n, b, "dirichlet", 0) for n, b in
            [((-1, 0), 0), ((1, 0), 1), ((0, -1), 0), ((0, 1), 1)]]


class TestIntegrated(unittest.TestCase):
    def test_mixed(self):
        for jitter in (0, 0.6):
            x = cloud(14, jitter)
            walls = [Plane((-1, 0), 0, "neumann", 0),
                     Plane((1, 0), 1, "neumann", 2),
                     Plane((0, -1), 0, "dirichlet", lambda q: q[0]**2),
                     Plane((0, 1), 1, "robin", lambda q: 4 + 2*q[0]**2, 2)]
            a, b = assemble_poisson(x, 4, walls, 2.5/14)
            exact = np.sum(x**2, axis=1)
            np.testing.assert_allclose(a @ exact, b, atol=1e-9, rtol=0)
            np.testing.assert_allclose(spsolve(a, b), exact, atol=1e-10, rtol=0)

    def test_oblique(self):
        x = cloud(16, 0.3)
        x[:, 0] += 0.4*x[:, 1]
        n = np.array([-1, 0.4])/np.hypot(1, 0.4)
        v = np.array([2, 3])
        walls = [Plane(n, 0, "neumann", n @ v),
                 Plane(-n, -n[0], "dirichlet", lambda q: q @ v),
                 Plane((0, -1), 0, "neumann", -3),
                 Plane((0, 1), 1, "neumann", 3)]
        a, b = assemble_poisson(x, 0, walls, 2.5/16)
        np.testing.assert_allclose(spsolve(a, b), x @ v, atol=1e-10, rtol=0)

    def test_refinement(self):
        for jitter in (0, 0.6):
            errors = []
            for m in (12, 24, 48):
                x = cloud(m, jitter)
                p = np.sin(np.pi*x).prod(axis=1)
                a, b = assemble_poisson(x, -2*np.pi**2*p, square(), 2.5/m)
                errors.append(np.linalg.norm(spsolve(a, b)-p)/np.linalg.norm(p))
            self.assertTrue(errors[2] < errors[1] < errors[0], errors)

    def test_images(self):
        x = cloud(14, 0.4)
        walls = [Plane((-1, 0), 0, "neumann", -1),
                 Plane((1, 0), 1, "robin", lambda q: 3 + 4*q[1], 2),
                 Plane((0, -1), 0, "dirichlet", lambda q: q[0]),
                 Plane((0, 1), 1, "neumann", 2)]
        a, b = assemble_poisson(x, 0, walls, 2.5/14, ghosts=True)
        self.assertEqual(a.shape, (len(x), len(x)))
        np.testing.assert_allclose(spsolve(a, b), x @ [1, 2], atol=1e-10, rtol=0)

    def test_reject(self):
        with self.assertRaisesRegex(ValueError, "gauge"):
            assemble_poisson(cloud(8), 0, [Plane((1, 0), 1, "neumann", 0)], 0.3)
        with self.assertRaisesRegex(ValueError, "deficient"):
            assemble_poisson(cloud(8), 0, square(), 0.1)
