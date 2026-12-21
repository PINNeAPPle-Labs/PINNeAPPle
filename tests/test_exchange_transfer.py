import unittest

import numpy as np

from pinneapple_data.cae.model import CellBlock, Mesh
from pinneapple_data.schema import AxisSpec, Field, PhysicsDataBundle
from pinneapple_data.schema.cae import bundle_from_mesh
from pinneapple_data.schema.exchange import ExchangeRejected, run_exchange
from pinneapple_data.schema.transfer import on_mesh, transfer
from pinneapple_veriphysics.findings import NOT_RUN, PASS


def grid(n, unit="m"):
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n+1)
    a = 2*x[:, None] - y
    return PhysicsDataBundle.from_arrays(
        {"axis:x": x, "axis:y": y, "field:p": a},
        fields=[Field.from_array("p", a, axes=["x", "y"], unit="Pa")],
        axes=[AxisSpec("x", unit), AxisSpec("y", unit)], source="affine",
    )


def mesh(points, kind="triangle"):
    nodes = np.asarray(points, dtype=float)
    cells = np.arange(len(nodes))[None, :]
    p = nodes @ [1., 2., 3.]
    m = Mesh(nodes, blocks=[CellBlock(kind, cells)], point_data={"p": p}, units={"p": "Pa"})
    return bundle_from_mesh(m, source="affine", license="unknown")


class TestTransfer(unittest.TestCase):
    def test_grid_and_reports(self):
        dest = grid(5)
        trace = run_exchange(grid(3), on_mesh(dest, fields={"p": "Pa"}),
                             checks={1: {"reference": dest["p"], "reference_field": "p"}})
        np.testing.assert_allclose(trace[-1]["p"], dest["p"], atol=1e-14)
        self.assertEqual(trace.reports[-1].subject, trace[-1].digest())
        status = {r.name: r.status for r in trace.reports[-1].results}
        self.assertEqual(status["reference"], PASS)
        self.assertEqual(status["conservation"], NOT_RUN)

    def test_block_before_next_step(self):
        for options in ({"require": ["reference"]}, {"reference": np.ones((3, 4)), "reference_field": "p"}):
            with self.assertRaises(ExchangeRejected) as error:
                run_exchange(grid(3), lambda b: b, lambda b: self.fail(), checks={1: options})
            self.assertEqual(error.exception.index, 1)

    def test_simplices(self):
        for kind, n in [("triangle", 2), ("tetra", 3)]:
            points = np.vstack([np.zeros(3), np.eye(3)[:n]])
            dest = mesh(points * .4, kind)
            trace = run_exchange(mesh(points, kind), on_mesh(dest, fields={"p": "Pa"}))
            np.testing.assert_allclose(trace[-1]["p"], dest["p"], atol=1e-14)

    def test_reject(self):
        with self.assertRaises(ValueError):
            transfer(grid(3), grid(5, "mm"), fields={"p": "Pa"})
        points = np.vstack([np.zeros(3), np.eye(3)[:2]])
        for offset in ([0, 0, .1], [.6, .6, 0]):
            with self.assertRaisesRegex(ValueError, "outside"):
                transfer(mesh(points), mesh(.1*points + offset), fields={"p": "Pa"})

    def test_grid_to_cae_and_back(self):
        nodes = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
        cells = CellBlock("triangle", np.array([[0, 1, 2], [1, 2, 3]]))
        dest = bundle_from_mesh(Mesh(nodes, blocks=[cells]), source="square", license="unknown")
        start = grid(4)
        trace = run_exchange(start, on_mesh(dest, fields={"p": "Pa"}),
                             on_mesh(start, fields={"p": "Pa"}))
        np.testing.assert_allclose(trace[1]["p"], [0, 2, -1, 1], atol=1e-14)
        np.testing.assert_allclose(trace[2]["p"], start["p"], atol=1e-14)
