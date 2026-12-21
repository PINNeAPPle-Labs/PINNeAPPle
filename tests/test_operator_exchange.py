import unittest

import numpy as np

from pinneapple_data.schema import AxisSpec, Field, PhysicsDataBundle
from pinneapple_tools.physics_workflows.exchange import (
    point_features, predict_pdeformer, prediction_bundle, predict_transolver,
)


def grid(location="nodal"):
    axes = [AxisSpec(a, "s" if a == "t" else "m") for a in "txyz"]
    arrays = {"axis:" + a: np.arange(n, dtype=np.float32) for a, n in zip("txyz", [1, 2, 3, 1])}
    p = np.zeros((1, 2, 3, 1))
    arrays["field:p"] = p
    field = Field.from_array("p", p, unit="Pa", axes=list("txyz"), location=location)
    return PhysicsDataBundle.from_arrays(arrays, axes=axes, fields=[field], source="fixture")


class ExchangeTest(unittest.TestCase):
    def test_cartesian_to_points_and_back(self):
        b = grid()
        def infer(model, dag, t, x, y, z):
            return (10 * x[None, :, None, None, None] + y[None, None, :, None, None])

        out = predict_pdeformer(None, None, b, outputs={"p": "Pa"}, inference=infer)
        a = point_features(out, coordinates={"y": "m", "x": "m"}, fields={"p": "Pa"})
        np.testing.assert_array_equal(a, [[j, i, 10*i+j] for i in range(2) for j in range(3)])
        restored = prediction_bundle(out, a[:, 2:], outputs={"q": "Pa"}, source="test")
        np.testing.assert_array_equal(restored["q"], out["p"])
        self.assertNotIn("p", restored)
        self.assertEqual(restored.manifest.provenance.config["parent_digest"], out.digest())
        self.assertFalse(b["p"].any())

    def test_invalid_inputs(self):
        for b, unit in [(grid("cell"), "Pa"), (grid(), "K")]:
            with self.assertRaises(ValueError):
                point_features(b, coordinates={}, fields={"p": unit})
        for bad in [np.ones((5, 1)), np.ones((6, 2)), np.full((6, 1), np.nan)]:
            with self.assertRaises(ValueError):
                prediction_bundle(grid(), bad, outputs={"p": "Pa"}, source="test")

    def test_torch_chunk_order(self):
        import torch

        class Probe(torch.nn.Linear):
            def forward(self, chunks, **kwargs):
                return [chunk[:, :, :1] for chunk in chunks]

        out = predict_transolver(Probe(2, 1).eval(), grid(), coordinates={"x": "m"},
                                 fields={"p": "Pa"}, outputs={"x_copy": "m"}, chunk_size=4)
        np.testing.assert_array_equal(out["x_copy"].ravel(), [0, 0, 0, 1, 1, 1])

    def test_cae_roundtrip(self):
        from pinneapple_data.cae.model import CellBlock, Mesh
        from pinneapple_data.schema.cae import bundle_from_mesh, bundle_to_mesh

        mesh = Mesh(np.eye(3), blocks=[CellBlock("triangle", np.array([[0, 2, 1]]))],
                    point_data={"p": np.arange(3.)}, units={"p": "Pa"})
        b = bundle_from_mesh(mesh, source="fixture", license="unknown", geometry_units="mm")
        with self.assertRaises(ValueError):
            point_features(b, coordinates={"x": "m"}, fields={})
        a = point_features(b, coordinates={"x": "mm"}, fields={"p": "Pa"})
        result = prediction_bundle(b, a[:, 1:], outputs={"q": "Pa"}, source="probe")
        back = bundle_to_mesh(result)
        np.testing.assert_array_equal(back.blocks[0].conn, mesh.blocks[0].conn)
        np.testing.assert_array_equal(back.point_data["q"], mesh.point_data["p"])

    def test_end_to_end_probe(self):
        import torch

        class Probe(torch.nn.Linear):
            def forward(self, chunks, **kwargs):
                return [chunk[:, :, 2:] for chunk in chunks]

        def infer(model, dag, t, x, y, z):
            return (x[:, None] + y[None, :])[None, :, :, None, None]

        pressure = predict_pdeformer(None, None, grid(), outputs={"p": "Pa"}, inference=infer)
        out = predict_transolver(
            Probe(3, 1).eval(), pressure, coordinates={"x": "m", "y": "m"},
            fields={"p": "Pa"}, outputs={"copy": "Pa"}, chunk_size=4,
        )
        np.testing.assert_array_equal(out["copy"], pressure["p"])
