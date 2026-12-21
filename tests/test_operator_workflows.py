import os
import shutil
import tempfile
import unittest
from importlib.util import find_spec

import numpy as np

from pinneapple_tools.physics_workflows.operators import (
    build_mesh_operator, grid_forward, mesh_forward, onescience_fno, pdeformer_grid,
)
from pinneapple_tools.physics_workflows.solvers import check_fem, pipe_drop
from pinneapple_tools.physics_workflows.validation import checked_run, pareto_search


class TestWorkflows(unittest.TestCase):
    def test_retry(self):
        out = checked_run({"n": 2}, solve=lambda s: 1 / s["n"],
                          validate=lambda original, r: ["refine"] if r > 0.2 else [],
                          revise=lambda original, history: {"n": 8})
        self.assertTrue(out["accepted"])
        self.assertEqual(len(out["history"]), 2)

    def test_block_repeat(self):
        out = checked_run({}, solve=lambda s: 1, validate=lambda s, r: ["bad"],
                          revise=lambda s, h: s)
        self.assertFalse(out["accepted"])
        self.assertIsNone(out["result"])
        self.assertEqual(len(out["history"]), 1)

    def test_grid(self):
        def predict(model, dag, *axes):
            return np.zeros((*map(len, axes), 1))
        out = pdeformer_grid(None, None, t=[0, 1], x=[1, 2, 3], inference=predict)
        self.assertEqual(out.shape, (2, 3, 1, 1, 1))
        with self.assertRaises(ValueError):
            pdeformer_grid(None, None, t=[0], x=[1], inference=lambda *args: np.zeros(1))

    def test_domain(self):
        with self.assertRaises(ValueError):
            pipe_drop(10, 0.05, 10)

    @unittest.skipUnless(find_spec("agentcfd"), "optional AgentCFD")
    def test_pipe(self):
        self.assertAlmostEqual(pipe_drop(10, .05, .02)["pressure_drop_pa"], 2.56512)

    @unittest.skipUnless(shutil.which("agentfem"), "optional AgentFEM CLI")
    def test_beam(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "beam")
            self.assertEqual(check_fem(path, initialize=True)["errors"], [])
            with self.assertRaises(FileExistsError):
                check_fem(path, initialize=True)

    @unittest.skipUnless(find_spec("optuna"), "optional Optuna")
    def test_pareto(self):
        study = pareto_search({"a": lambda: (0., 1.), "b": lambda: (1., 0.), "c": lambda: (2., 2.)},
                              lambda factory, trial: factory(), trials=3)
        self.assertEqual({t.params["architecture"] for t in study.best_trials}, {"a", "b"})

    @unittest.skipUnless(find_spec("onescience"), "optional OneScience")
    def test_fno(self):
        import torch
        model = onescience_fno(in_chan=2, out_chan=2, n_case_params=1, loss_fn=torch.nn.MSELoss(),
                               num_layers=2, modes1=3, modes2=3, hidden_dim=8)
        x = torch.randn(2, 2, 16, 16, requires_grad=True)
        y = grid_forward(model, x, torch.zeros(2, 1))
        self.assertEqual(y.shape, x.shape)
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    @unittest.skipUnless(os.getenv("TRANSOLVER3_ROOT") and os.getenv("HNO_ROOT"), "local checkouts")
    def test_mesh_models(self):
        import torch
        for name, root in [("transolver3", "TRANSOLVER3_ROOT"), ("hno_airfrans", "HNO_ROOT")]:
            with self.subTest(name=name):
                model = build_mesh_operator(name, os.environ[root], space_dim=3, fun_dim=0, n_layers=2,
                                            n_hidden=32, n_head=4, out_dim=2, slice_num=4)
                x = torch.randn(13, 3, requires_grad=True)
                kw = {"chunk_size": 5} if name == "transolver3" else {"positions": x[:, :2]}
                y = mesh_forward(model, name, x, **kw)
                self.assertEqual(tuple(y.shape), (13, 2))
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
