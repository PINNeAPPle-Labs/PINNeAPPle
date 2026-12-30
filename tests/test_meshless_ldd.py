"""Manufactured checks for exposed surfaces, mixed walls and projection."""

import unittest

import numpy as np
from scipy.sparse.linalg import spsolve

from pinneapple_simulation.meshless.integrated import Plane, assemble_poisson
from pinneapple_simulation.meshless.ldd import ldd_sum


def grid(m, dim):
    return np.indices((m,) * dim).reshape(dim, -1).T / (m - 1)


class TestLDD(unittest.TestCase):
    def test_disordered(self):
        for dim in (2, 3):
            x = grid(7, dim)
            edge = ((x == 0) | (x == 1)).any(axis=1)
            x[~edge] += np.random.default_rng(13).uniform(-0.035, 0.035, x[~edge].shape)
            op = ldd_sum(x, 2.5/6)
            np.testing.assert_array_equal(op.surface, edge)
            np.testing.assert_allclose(op.lap @ x, 0, atol=1e-10)
            np.testing.assert_allclose(op.grad(x.sum(axis=1)), 1, atol=1e-11)
            p = (x*x).sum(axis=1)
            np.testing.assert_allclose(op.lap @ p, 2*dim, atol=1e-10)
            np.testing.assert_allclose(op.poisson(2*dim, p), p, atol=1e-10, rtol=0)

    def test_tank(self):
        for dim in (2, 3):
            x = (grid(8, dim)*7 + 0.5)/8
            walls = [Plane(-n, 0, "neumann", float(n[-1])) for n in np.eye(dim)]
            walls.extend(Plane(n, 1, "neumann", 0) for n in np.eye(dim)[:-1])
            op = ldd_sum(x, 2.5/8, walls=walls)
            np.testing.assert_array_equal(op.surface, x[:, -1] == 7.5/8)
            for ghosts in (False, True):
                a, b = assemble_poisson(x, 0, walls, 2.5/8, ghosts=ghosts, free_surface=0)
                np.testing.assert_allclose(spsolve(a, b), 7.5/8 - x[:, -1], atol=1e-10, rtol=0)

    def test_hodge(self):
        for dim in (2, 3):
            errors = []
            for m in (6, 10):
                x = grid(m, dim)
                op = ldd_sum(x, 2.5/(m-1))
                v = np.column_stack([
                    np.pi*np.cos(np.pi*x[:, k])*np.sin(np.pi*np.delete(x, k, axis=1)).prod(axis=1)
                    for k in range(dim)])
                u, p, r = op.hodge(v)
                interior = ~op.surface
                defect = op.lap @ p - op.div(op.grad(p))
                np.testing.assert_allclose(r[interior], defect[interior], atol=1e-10, rtol=0)
                np.testing.assert_allclose(u + op.grad(p), v, atol=1e-12)
                errors.append(np.linalg.norm(r[interior])/np.linalg.norm(op.div(v)[interior]))
            self.assertLess(errors[1], errors[0])
            self.assertLess(errors[0], 1)

    def test_cube_mixed(self):
        x = (grid(7, 3)*6 + 0.5)/7
        walls = [Plane(-n, 0, "neumann", 0) for n in np.eye(3)]
        walls.extend([Plane((1, 0, 0), 1, "neumann", 2),
                      Plane((0, 1, 0), 1, "dirichlet", lambda q: q @ q),
                      Plane((0, 0, 1), 1, "robin", lambda q: 2 + q @ q, 1)])
        a, b = assemble_poisson(x, 6, walls, 2.5/7)
        np.testing.assert_allclose(spsolve(a, b), (x*x).sum(axis=1), atol=1e-10, rtol=0)

    def test_bad_support(self):
        with self.assertRaisesRegex(ValueError, "deficient"):
            ldd_sum(grid(5, 2), 0.1)
        with self.assertRaisesRegex(ValueError, "anchor"):
            ldd_sum(grid(5, 2), 0.6, surface=np.zeros(25, bool))
