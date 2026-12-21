import os
import tempfile
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from pinneapple_tools.physics_workflows.bridges import darcy_forward, darcy_graph, load_pdeformer, mcp_sim
from pinneapple_tools.physics_workflows.operators import pdeformer_grid
from pinneapple_tools.physics_workflows.validation import pareto_search


class IntegrationTests(unittest.TestCase):
    def test_agents(self):
        agents = Mock()
        agents.clarify.return_value = "heat equation"
        agents.parse.return_value = {"target": 4}
        agents.build_code.return_value = "draft"
        agents.diagnose_and_fix.return_value = {"after_code": "revised"}
        agents.generate_report.return_value = "ok"
        options = dict(clarifier=agents, parser=agents, builder=agents, diagnosis=agents, insight=agents,
                       execute=lambda code: ({"draft": 2, "revised": 4}[code], ""),
                       validate=lambda prompt, spec, value: [] if value == spec["target"] else ["bad"])
        run = mcp_sim("heat", **options)
        self.assertEqual((run["result"], len(run["history"]), run["report"]), (4, 2, "ok"))
        agents.diagnose_and_fix.return_value = {"after_code": "draft"}
        run = mcp_sim("heat", **options)
        self.assertFalse(run["accepted"])
        self.assertEqual(len(run["history"]), 1)
        agents.generate_report.assert_called_once()

    @unittest.skipUnless(find_spec("optuna"), "Optuna")
    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            opts = dict(storage=f"sqlite:///{tmp}/study.db", study_name="channel")

            def score(candidate, trial):
                return candidate, 1 - candidate

            for budget in (2, 3, 3):
                study = pareto_search({"a": 0, "b": 1}, score, trials=budget, **opts)
                self.assertEqual(len(study.trials), budget)
            with self.assertRaises(ValueError):
                pareto_search({"a": 0}, score, **opts)

    @unittest.skipUnless(find_spec("mindspore"), "MindSpore")
    def test_checkpoint_and_grid(self):
        import mindspore as ms

        class Probe(ms.nn.Cell):
            def __init__(self):
                super().__init__()
                self.weight = ms.Parameter(ms.Tensor(2., ms.float32), name="weight")

            def construct(self, typ, scalar, function, indegree, outdegree, bias, pos, coords):
                return coords[:, :, :1] * self.weight + coords[:, :, 1:2] + bias

        zero = np.zeros((1, 1), dtype=np.float32)
        dag = SimpleNamespace(node_type=zero, node_scalar=zero, node_function=zero,
                              in_degree=zero, out_degree=zero, spatial_pos=zero, attn_bias=zero,
                              n_vars=2, get_spatial_pos_attn_bias=lambda j: (zero, zero + j))
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/probe.ckpt"
            ms.save_checkpoint(Probe(), path)
            model = load_pdeformer(Probe(), path)
            out = pdeformer_grid(model, dag, t=[0, 1], x=[0, 1, 2], chunk_size=4)
            np.testing.assert_allclose(out[:, :, 0, 0, 0], [[0, 1, 2], [2, 3, 4]])
            np.testing.assert_allclose(out[..., 1], out[..., 0] + 1)

    @unittest.skipUnless(os.getenv("PINNEAPPLE_DARCY_STAR"), "external GraphFNO")
    def test_graph(self):
        import torch
        from PI_Sp2GNO.pigno.models.darcy_star.Sp2GNO_frigate import GraphFNO

        model = darcy_graph(GraphFNO, nodes=8, modes=4, width=8)
        edges = torch.arange(8)
        batch = SimpleNamespace(
            x=None, pos=torch.rand(1, 8, 2), U=torch.eye(8)[None], lambdas=edges[None],
            edge_index=torch.stack((edges, edges.roll(1)))[None], edge_weight=torch.ones(1, 8),
            edge_dist=torch.ones(1, 8), lifshitz_embedding=torch.rand(1, 8, 16),
            f_bc=torch.randn(1, 456, 3, requires_grad=True))
        y = darcy_forward(model, batch)
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(batch.f_bc.grad).all())
        batch.edge_index[0, 0, 0] = 9
        with self.assertRaises(ValueError):
            darcy_forward(model, batch)
