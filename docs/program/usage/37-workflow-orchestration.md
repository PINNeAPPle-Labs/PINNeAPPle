# 37 — Workflow orchestration

`pinneapple_core.workflows` runs a graph of steps with typed output ports, a content-hash cache, per-attempt
directories, retry, cancellation, and a record that is enough to rebuild the workflow and replay it. The five
properties are not features alongside each other: a step's identity is the hash of its definition and its inputs, so
"the same workflow" is a measurable claim rather than a naming convention.

## Template

```python
import tempfile
from pathlib import Path

from pinneapple_core.workflows import Workflow, WorkflowRunner, check_outputs
from pinneapple_core.workflows.dag import Step, WorkflowError
from pinneapple_core.workflows.events import dag_hash

root = Path(tempfile.mkdtemp())
emit = root / "emit.py"                            # one step body, standing in for a solver call
emit.write_text("import json, pathlib\n"
                "kwargs = json.loads(pathlib.Path('params.json').read_text())\n"
                "pathlib.Path('outputs.json').write_text(json.dumps(kwargs))\n")

workflow = Workflow("pipe-check", [
    Step("mesh", "python", {"script": str(emit), "kwargs": {"cells": 2400}}, produces={"cells": "number"}),
    Step("solve", "python", {"script": str(emit), "kwargs": {"drop": 145.1}}, needs=["mesh"],
         produces={"drop": "number"}),
])
runner = WorkflowRunner(root / "runs")
first, second = runner.run(workflow), runner.run(workflow)
print({step["step_id"]: step["status"] for step in runner.steps(first["id"])},
      {step["step_id"]: step["status"] for step in runner.steps(second["id"])})
print("same graph:", dag_hash(workflow.to_dict()) == dag_hash(runner.workflow(first["id"]).to_dict()))
print(runner.steps(first["id"])[1]["outputs"])

try:
    check_outputs(Step("solve", "python", produces={"drop": "number"}), {"drop": "145.1"})
except WorkflowError as exc:
    print("refused:", exc)
```

**What to expect.** `{'mesh': 'done', 'solve': 'done'} {'mesh': 'skipped', 'solve': 'skipped'}` — the second run
reuses the first by content hash, and the reuse is recorded (`reused_from` on the step, a `step.finished` event
carrying it). `same graph: True` because the definition stored in the run record and the submitted one hash the same;
`runner.workflow(run_id)` is that record read back, which is what makes a run reproducible from an id. The step's
outputs come back as `{'drop': 145.1, 'dry_run': False}`.

The declared port is a contract enforced on what the step returned, and the refusal names the port and the type it
declared: `step 'solve' did not honour its declared outputs: 'drop' is str, declared 'number'` — `'bool'` is
deliberately not a `'number'`. Adapters (`command`, `python`, `openfoam`, `calculix`) all pass their outputs through
that check before a step counts as done.

## Where it lives

- `pinneapple_core/workflows/dag.py` — `Step` (`produces`, `needs`, `inputs`, `retries`, `group`), `Workflow`
  (validation, topological `order()`), `TYPES`, `check_outputs`, `workflow_from_cases`.
- `pinneapple_core/workflows/engine.py` — `WorkflowRunner` (cache, resume, cancellation, `step_hash`, `steps`,
  `events_of`, `workflow`, `log`), `_remote_refusal`.
- `pinneapple_core/workflows/events.py` — `dag_hash`, the structured event stream; `executors.py` (local/docker/
  slurm); `adapters.py` (command/python/openfoam/calculix).
- Tests: `tests/test_workflow_orchestration.py` (17), `tests/test_workflow_events.py`,
  `tests/test_workflow_remote_executors.py`.
