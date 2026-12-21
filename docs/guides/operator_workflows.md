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
- [PDEformer-2](https://github.com/functoreality/pdeformer-2) needs a configured
  MindSpore environment, checkpoint, model and DAG. From that checkout pass
  inference=src.inference.inference_cartesian to operators.pdeformer_grid with
  t, x and optional y, z vectors. Only the array contract was tested.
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

validation.checked_run takes JSON-like configurations and trusted solve, validate and
revise callbacks. The original problem stays fixed for validation. The loop rejects
repeated configurations and keeps a history for each run. Inspired by
[KAIST MCP-SIM](https://github.com/KAIST-M4/MCP-SIM), it does not run their agents
or generate code. Physical constraints belong in the validator.

Run `python -m unittest discover -s tests -p test_operator_workflows.py`.
Optional tests skip when their providers are absent. No third-party weights are bundled.
