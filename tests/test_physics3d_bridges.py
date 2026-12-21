import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from pinneapple_analysis.benchmark.knn_ood import KNNDomain
from pinneapple_neural.architectures.physics3d import build_3d, online_pairs, volume_forward
from pinneapple_simulation.accelerated_foam.guarded import GuardedWarmStart
from pinneapple_simulation.accelerated_foam.ldu import from_csr
from pinneapple_simulation.accelerated_foam.solvers import pcg
from pinneapple_tools.nvidia.cfd_inference import domino_infer


class PhysicsBridgeTests(unittest.TestCase):
    def setUp(self):
        self.system = from_csr([[2., -1.], [-1., 2.]], np.array([1., 0.]))
        self.zero = np.zeros(2)

    def test_damped_pressure_then_pcg(self):
        guard = GuardedWarmStart(lambda s, x: [1.2, 0.6])
        x = guard.guess(self.system, self.zero)
        self.assertEqual(guard.last["fraction"], 0.5)
        result = pcg(self.system, x)
        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.x, [2 / 3, 1 / 3])

    def test_fallbacks(self):
        for bad in ([0.], [np.nan, 0.], [-1., 0.]):
            guard = GuardedWarmStart(lambda s, x, value=bad: value)
            np.testing.assert_equal(guard.guess(self.system, self.zero), self.zero)
            self.assertFalse(guard.last["accepted"])

    def test_coupled(self):
        self.system.meta["nCoupledInterfaces"] = 1
        model = MagicMock()
        GuardedWarmStart(model).guess(self.system, self.zero)
        model.guess.assert_not_called()

    def test_domain(self):
        score = KNNDomain({"v": [0, 1, 2, 3]}, {"v": [0.1, 1.2]}, k=1)
        np.testing.assert_equal(score.outside({"v": [1, 10]}), [False, True])
        with self.assertRaises(ValueError):
            score({"v": [np.nan]})

    def test_optional_models(self):
        with patch("pinneapple_neural.architectures.physics3d.import_module") as imp:
            for name, cls in [("p3d_s", "P3D_S"), ("smart", "SMART"), ("isla", "ISLA"),
                              ("tadpole", "TadpoleAutoencoder"), ("tadpole_encoder", "TadpoleEncoder")]:
                self.assertIs(build_3d(name), getattr(imp.return_value, cls).return_value)
        x = np.zeros((1, 3, 4, 4, 4))
        self.assertIs(volume_forward(lambda v: SimpleNamespace(sample=v), x), x)
        self.assertIs(volume_forward(lambda v: v, x), x)
        with self.assertRaises(ValueError):
            volume_forward(lambda v: v, x[0])

    def test_online_numpy(self):
        initial = np.zeros(1)
        pairs = list(online_pairs(lambda x: np.add(x, 1, out=x), initial, 3))
        self.assertEqual([(x.item(), y.item()) for x, y in pairs], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(initial.item(), 0)

    def test_online(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        pairs = list(online_pairs(lambda x: x.add_(1), torch.zeros(1), 3))
        self.assertEqual([(x.item(), y.item()) for x, y in pairs], [(0, 1), (1, 2), (2, 3)])

    def test_nim_contract(self):
        nim = MagicMock()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"physicsnemo.cfd.evaluation.nims": nim}):
            mesh = Path(tmp) / "test.stl"
            mesh.touch()
            domino_infer(mesh, 10.)
            args = nim.call_domino_nim.call_args.kwargs
            self.assertEqual(args["data"]["stream_velocity"], "10.0")
            self.assertEqual(args["stl_path"], str(mesh))
