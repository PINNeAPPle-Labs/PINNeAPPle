# 32 — PINNeAPPle Studio integration

A pipeline you edit in code and run without a notebook, plus the measurement that the Studio's apps are doors onto
the library rather than second copies of it. The editing verbs live on `pinneapple_flow.schema.Flow` — `add_node`,
`connect`, `disconnect`, `remove_node`, `set_params`, `check` — and each either leaves the document valid or raises
with the reason, so an edit cannot produce a flow that only fails at run time. The duplication audit is
`pinneapple_studio.duplication`.

## Template

```python
import tempfile
from pathlib import Path

from pinneapple_flow.runtime import run
from pinneapple_flow.schema import Flow, validate_flow

folder = Path(tempfile.mkdtemp())

flow = Flow(name="editor check", description="built by a script, not a notebook")
flow.add_node("geo", "geometry.domain",
              params={"dimension": 1, "x_range": [-1.0, 1.0], "time_dependent": True, "t_range": [0.0, 1.0]},
              label="Domain")
flow.add_node("mesh", "geometry.mesh", params={"n": 33, "n_t": 11}, label="Mesh")
flow.connect("geo", "mesh", source_port="geometry", target_port="geometry")

flow.check()
print([node["id"] for node in flow.to_dict()["nodes"]], validate_flow(flow))
flow.set_params("mesh", n=65)                       # the edit an editor makes
path = flow.save(folder / "flow.json")

result = run(path, workdir=folder / "work")
print(result.status, {name: node["status"] for name, node in result.nodes.items()})
mesh = result.nodes["mesh"]["outputs"]["mesh"]
print(mesh["n"], mesh["geometry"]["bounds"])        # the parameter reached the artifact
```

**What to expect.** `['geo', 'mesh'] []` for the document and its issues, then `done {'geo': 'done', 'mesh':
'done'}` from a headless run, and `{'x': 65} {'x': [-1.0, 1.0]}` — the `n=65` set after the flow was built is the
mesh the engine produced, which is the evidence that the edit reached the run and not only the JSON.

The Studio's own claim — that its apps compute nothing of their own — is a measurement, not a style rule:

```python
import json

from pinneapple_studio import duplication

audits = duplication.audit_apps()                    # parses every app and fingerprints the library
print(json.dumps(duplication.summary(audits), indent=1))
print(duplication.problems(audits))
```

**What to expect.** A summary of the `apps/` tree — `{"apps": 69, "by_status": {"delegates": 66, "no code": 3},
"duplicates": 0, "computes_alone": [], "copying": [], "with_numerics": 31}` — and `[]` from the gate, which is what
`python -m pinneapple_studio duplication` exits 1 on. This block takes about twenty seconds because it fingerprints
every function in the library to compare against; the gate itself is the same code.

## Where it lives

- `pinneapple_flow/schema.py` — `Flow` with the six editing verbs, `check`, `save`/`load`, `validate_flow`,
  `FlowError` (which carries the issues, not only a message).
- `pinneapple_flow/runtime.py` — `run(path, workdir=...)`, the headless engine and the artifacts it returns.
- `pinneapple_studio/duplication.py` — `audit_apps`, `summary`, `problems`, `markdown`, `fingerprint`; the gate is
  `python -m pinneapple_studio duplication` and the table is `docs/studio/DUPLICATION.md`.
- `pinneapple_studio/` — `catalog`, `search`, `gallery`, `runner`, `api.router`: the Studio's server side.
- Tests: `tests/test_flow_editor.py` (15), `tests/test_studio_duplication.py` (the audit's own detection, proven on
  a synthetic apps/ tree).
