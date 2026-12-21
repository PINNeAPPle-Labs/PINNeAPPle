from types import SimpleNamespace
import unittest

import numpy as np
import torch

from pinneapple_data.schema import AxisSpec, Field, PhysicsDataBundle
from pinneapple_data.schema.exchange import (
    grid_stage, pipeline_stage, point_stage, run_exchange, solver_stage, torch_predictor,
)
from pinneapple_pipeline.pipeline import SurrogatePipeline
from pinneapple_simulation.numerical_solvers.fdm import FDMSolver


AXES = {"x": "m", "y": "m"}


def domain():
    f = np.ones((5, 7))
    return PhysicsDataBundle.from_arrays(
        {"axis:x": np.arange(5.), "axis:y": np.arange(7.) / 2, "field:f": f},
        fields=[Field.from_array("f", f, axes=list(AXES), unit="1/m^2")],
        axes=[AxisSpec(k, v) for k, v in AXES.items()], source="unit forcing",
    )


class TestExchange(unittest.TestCase):
    def test_fdm_torch_pipeline(self):
        solver = FDMSolver()
        solve = solver_stage(lambda b: solver.solve(torch.tensor(b["f"]), dx=1., dy=.5),
                             source="fdm", fields={"f": "1/m^2"}, axes=AXES, outputs={"u": "1"})
        scale = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            scale.weight.fill_(2)
        model = point_stage(torch_predictor(scale.eval()), source="double", coordinates={},
                            fields={"u": "1"}, outputs={"v": "1"})
        pipeline = SurrogatePipeline(name="exchange")
        predictor = SimpleNamespace(input_names=["v"], output_names=["w"], predict_array=lambda x: x / 2)
        pipeline.state = SimpleNamespace(model_object=predictor)
        restore = pipeline_stage(pipeline, source="restore", coordinates={},
                              fields={"v": "1"}, outputs={"w": "1"})
        initial, solved, scaled, final = run_exchange(domain(), solve, model, restore)
        u = solved["u"]
        np.testing.assert_array_equal(scaled["v"], 2 * u)
        np.testing.assert_array_equal(final["w"], u)
        np.testing.assert_array_equal(u[[0, -1]], 0)
        np.testing.assert_array_equal(u[:, [0, -1]], 0)
        laplace = np.diff(u, n=2, axis=0)[:, 1:-1] + 4 * np.diff(u, n=2, axis=1)[1:-1]
        np.testing.assert_allclose(-laplace, initial["f"][1:-1, 1:-1], atol=2e-6)
        self.assertEqual(final.manifest.provenance.config["parent_digest"], scaled.digest())

    def test_grid_channels(self):
        for axis in (0, -1):
            stage = grid_stage(lambda x: np.concatenate([x, -x], axis=axis), axes=AXES,
                               fields={"f": "1/m^2"}, outputs={"a": "1/m^2", "b": "1/m^2"},
                               source="pair", channel_axis=axis)
            result = stage(domain())
            np.testing.assert_array_equal(result["b"], -domain()["f"])

    def test_fail_closed(self):
        for axes in ({"y": "m", "x": "m"}, {"x": "mm", "y": "m"}):
            with self.assertRaises(ValueError):
                grid_stage(lambda _: self.fail(), axes=axes, source="bad",
                           fields={"f": "1/m^2"}, outputs={"a": "1"})(domain())
        with self.assertRaises(ValueError):
            solver_stage(lambda b: b["f"].T, axes=AXES, source="bad", fields={},
                         outputs={"a": "1"}, extract=lambda x: x)(domain())
        with self.assertRaises(TypeError):
            run_exchange(domain(), lambda b: b["f"], lambda _: self.fail())

    def test_wrong_names_same_width(self):
        pipeline = SurrogatePipeline(name="names")
        model = SimpleNamespace(input_names=["y", "x"], output_names=["w"])
        pipeline.state = SimpleNamespace(model_object=model)
        with self.assertRaisesRegex(ValueError, "channel names"):
            pipeline_stage(pipeline, source="bad", coordinates=AXES,
                           fields={}, outputs={"w": "1"})(domain())
