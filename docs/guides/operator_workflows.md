# Optional operator and solver workflows

The Python entry points are under pinneapple_tools.physics_workflows.
The dependencies below are optional. No checkout is fetched automatically.
Only select trusted upstream directories since the adapter executes their Python modules.
Save state_dict plus the constructor configuration instead of pickling dynamic classes.

## Reproduce the small mesh comparison

Install PINNeAPPle and torch, timm, einops and optuna. Set TRANSOLVER3_ROOT to a
[Transolver-3](https://github.com/thuml/Transolver-3) checkout and HNO_ROOT to a
[Hyperbolic Neural Operator](https://github.com/GuobaPei/Hyperbolic-Neural-Operator) checkout.
Run `python examples/cfd/mesh_operator_search.py`. The tested Git blob IDs were
d5a7afc320873306b05cca7183c0383acc07b109 (Transolver-3)
and 6c613b325a469b06671004e9aa63d2fc69f5a537 (HNO AirfRANS).

Both use a 5 by 17 planar grid, 300 Adam steps, learning rate 0.002, seed 42 and
a held-out amplitude of 1.25. In one CPU run with PyTorch 2.16 and Optuna 5.1,
Transolver-3 reached 0.0953 relative L2 and 1.4097 combined residual.
HNO reached 0.3278 and 0.7592. The second objective combines normalized transverse
momentum imbalance and wall error. Lower is better for both. Neither model dominates.
This checks a training path on synthetic data. It cannot establish industrial accuracy.

validation.pareto_search enqueues each architecture once before sampling more trials.
Pass a callback taking a candidate and Optuna trial and returning validation error
and physical residual. Use a separate final test set for performance claims.

## Other providers

- [OneScience](https://github.com/onescience-ai/OneScience) CFDBench Fno2d uses
  operators.onescience_fno and grid_forward. Input has shape [B,C,H,W].
  Tested with the upstream model and its source dependencies in isolation.
- [PDEformer-2](https://github.com/functoreality/pdeformer-2) uses the upstream
  MindSpore network and equation DAG. Use bridges.load_pdeformer on a fresh matching
  network with a local checkpoint or pass an already configured inference model.
  The default path evaluates each component in chunks and returns [t,x,y,z,variable].
  A custom inference callback remains available for comparison with upstream.
- [AgentCFD](https://github.com/haoming-luo/agentcfd) 0.1.0a5 provides a laminar
  pipe reference. The check tests formula consistency, not experimental accuracy.
- [AgentFEM](https://github.com/haoming-luo/agentfem) 0.5.6 must be on PATH.
  Structural checks do not run a numerical solve. Use runtime=True for dependency checks.

```python
from pinneapple_tools.physics_workflows.solvers import pipe_drop, check_fem

print(pipe_drop(length=10, diameter=0.05, velocity=0.02))
# For a new directory only
print(check_fem("beam", initialize=True))
```

## Reproducible optional checks

```python
from pinneapple_tools.physics_workflows import bridges, operators

def predict(network, checkpoint, dag):
    model = bridges.load_pdeformer(network, checkpoint)
    return operators.pdeformer_grid(model, dag, t=[0., 0.5], x=[0., 0.5, 1.], chunk_size=4)
```

MindSpore 2.11 with NumPy 1.26.4 passed checkpoint reload and a two-component
synthetic probe across uneven chunks. No published PDEformer weights were evaluated.

For [piG-Sp2GNO](https://github.com/csccm-iitd/piG-Sp2GNO) use a separately
authorized checkout. The README displays MIT but we could not verify a license file.
No code, data or checkpoints from that project are redistributed. Put the trusted
repository root on PYTHONPATH and set PINNEAPPLE_DARCY_STAR=1 for the optional test.

```python
from PI_Sp2GNO.pigno.models.darcy_star.Sp2GNO_frigate import GraphFNO
from pinneapple_tools.physics_workflows.bridges import darcy_graph, darcy_forward

def darcy_case(batch, dataset):
    model = darcy_graph(GraphFNO, nodes=batch.pos.shape[1], modes=4, dataset=dataset)
    return model, darcy_forward(model, batch)
```

Use the upstream single-graph Darcy-star batch with 456 boundary samples.
The CPU forward/backward test used synthetic tensors, PyTorch 2.9.1 and
torch-geometric 2.4.0. PyG 2.8.1 failed on this upstream message-passing layer.
Use an isolated environment. Train or restore weights before interpreting outputs.

## Agent correction and campaign restart

validation.checked_run supports trusted configuration callbacks. For the five
[KAIST MCP-SIM](https://github.com/KAIST-M4/MCP-SIM) agents, bridges.mcp_sim
takes clarifier, parser, builder, diagnosis and optional insight instances.
The caller provides an isolated executor and a separate validator. Never pass
untrusted code directly to eval, exec or a shell. The agent report is commentary
on code. Acceptance comes from the numerical validator. Upstream agents may log
prompts to disk and send content to external services.

Place the trusted MCP-SIM checkout on PYTHONPATH. Run examples/cfd/mcp_sim_offline.py
from a temporary working directory using LangChain 0.3.27 and langchain-openai
0.3.35. The example supplies a logging shim, synthetic responses and an allowlist
of two mesh choices. It runs the real agent methods without network calls.

For Optuna 5.1 use validation.pareto_search with storage="sqlite:///channel.db"
and study_name="channel-v1". Trials is the total completed-trial target for one
sequential worker. Use a new study name when data, metrics or training budgets
change. The adapter checks candidate names, seed and objective directions.
Restarting does not restore sampler random state.

Run unittest discovery on tests/test_operator_workflows.py and tests/test_physics_bridges.py
in their respective optional environments. Missing providers skip optional tests.
