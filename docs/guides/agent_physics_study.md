# A bounded study via the PhysicalProblem agent tools

The first registry entry is an **experimental**, local numerical study using
the analytic Burgers preset. A tool client can call `physical_study_tools`
to discover seven operations and then `physical_study` to run them in one
bounded workflow. The same operations are registered for Python callers.

```bash
python -m pip install 'pinneapple[mcp]'
python -m pinneapple_mcp --workdir ./runs/mcp
```

From a client, call `physical_study` with `{"nu": 0.055}`. Or use Python:

```python
from pinneapple_mcp.study import run_study

study = run_study(0.055)
print(study["passed"])
print(study["stages"]["evaluate"]["max_relative_l2"])
print(study["stages"]["inverse"]["recovered_nu"])
```

The result contains the problem fingerprint, simulation grid, surrogate fit,
held-out error, inverse estimate and residual, objective values for a fixed
set of tested candidates, a platform-independent plot specification, and an
interpolated query. The inverse demonstration uses synthetic observations from
the same analytic model. Its error is not evidence of performance on sensor data.
The optimization result is the best tested point, not a guarantee of a global
minimum. Requests outside the declared parameter or query bounds are rejected.

The tool cannot accept an arbitrary solver, execute user code, access a URL,
or open a user-supplied file. Other physics cases and external solvers are
outside this experimental registry's scope.

Local integration tests: `python -m pytest tests/test_physical_study_agent.py`.
