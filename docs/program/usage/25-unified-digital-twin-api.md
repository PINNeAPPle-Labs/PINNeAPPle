# 25 — Unified Digital Twin API

One object with the whole lifecycle: `create`, `update`, `predict`, `simulate`, `visualize`, `validate`, `save`,
`load`. A twin used to be two objects — a runtime fed by sensors and a calibrated package with a validity
envelope — and neither could answer the other's verbs. `pp.twin.Twin` holds one of each and delegates, and it
refuses a verb by name when the half that answers it is absent, rather than returning an empty dict that reads
like a pass. The namespace is `pp.twin` (`pinneapple.twin`), a door onto `pinneapple_systems.digital_twin`.

## Template

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_systems.digital_twin.state import Observation
from pinneapple_systems.digital_twin.twin import DigitalTwin


def model(points):                      # a field on the coordinates; no mesh, no torch module
    return {"u": 2.0 * np.asarray(points, dtype=float)[:, 0]}


def plant(controls):                    # the plant's own arithmetic: one step of the process
    return {"T": float(controls["T"]) - 0.1 * float(controls.get("u", 0.5)) * (float(controls["T"]) - 20.0)}


x = np.linspace(0.0, 1.0, 5)
runtime = DigitalTwin(model, field_names=["u"], coord_names=["x"])
runtime.set_domain_coords({"x": x})
twin = pp.twin.Twin(name="loop", runtime=runtime, process=plant)
flow = np.linspace(10.0, 20.0, 60)
twin.package = pp.twin.Twin.build({"flow": flow, "head": 30.0 - 0.4 * flow}, "linear", "head", "flow").package

print(twin.capabilities())                                          # all eight, from what it holds
state = twin.update(Observation(timestamp=1.0, sensor_id="s1", values={"u": 1.0}))
print(sorted(state))                                                # fields, coords, residuals, metadata and the rest
print(twin.predict({"flow": np.array([12.0, 15.0])}).n_rows)        # the calibrated half answers
print([round(step["T"], 2) for step in twin.simulate({"T": 80.0, "u": 0.5}, steps=3)])

folder = Path(tempfile.mkdtemp())
written = twin.visualize(folder / "state")                          # a VTU and the picture of the same numbers
print(written["vtu"].endswith(".vtu"), written["image"].endswith(".png"))
print(twin.validate({"flow": np.array([12.0, 25.0])})["inside"])     # 25 is outside the calibrated record

path = twin.save(folder / "loop.json")
print(sorted(pp.twin.Twin.load(path, model=model).loaded))           # both halves back
```

**What to expect.** `{'create': True, 'update': True, 'predict': True, 'simulate': True, 'visualize': True,
'validate': True, 'save': True, 'load': True}`, then `['coords', 'fields', 'metadata', 'residuals', 'timestamp']`,
`2`, `[77.0, 74.15, 71.44]` (the plant cooling itself), `True True`, `False` (the scenario leaves the envelope),
and `['package', 'runtime', 'runtime_needs_model']`. A runtime's model is code, so `load` says it was rebuilt from
the `model=` handed back to it rather than unpickled from the file.

What a twin cannot do is as much a part of the API as what it can:

```python
import numpy as np

import pinneapple as pp
from pinneapple_systems.digital_twin.api import TwinIncomplete
from pinneapple_systems.digital_twin.state import Observation

flow = np.linspace(10.0, 20.0, 60)
fit = pp.twin.Twin.build({"flow": flow, "head": 30.0 - 0.4 * flow}, "linear", "head", "flow")
print(fit.capabilities())
try:
    fit.simulate({"flow": 12.0})                    # a fit is not the physics
except TwinIncomplete as refusal:
    print(str(refusal).split(" -- ")[0])

empty = pp.twin.Twin(name="empty")
print(empty.capabilities())
for verb, argument in (("update", Observation(timestamp=0.0, sensor_id="s", values={"u": 1.0})),
                       ("predict", {"x": np.array([0.0])}),
                       ("validate", None)):
    try:
        getattr(empty, verb)() if argument is None else getattr(empty, verb)(argument)
    except TwinIncomplete as refusal:
        print(verb, "->", str(refusal).split(":")[-1].strip())
```

**What to expect.** The package alone answers `predict`, `validate`, `save` and nothing else —
`{'create': True, 'update': False, 'predict': True, 'simulate': False, 'visualize': False, 'validate': True,
'save': True, 'load': True}` — and `simulate` refuses with `twin 'twin' has no process model to simulate: pass
process=step(controls)->state to the twin, or use a calibrated package and predict() instead`. An empty twin answers
only `create` and `load`, and each missing verb names its missing half: `update -> build one with
Twin.from_runtime(DigitalTwin(...)) or Twin(build_twin(...))`, `predict -> twin 'empty' has nothing to predict
with`, `validate -> validate() needs the calibrated half (build_twin), not a runtime state`. A refusal that names
the argument to pass is the difference between an empty dict that reads like a pass and an error a caller can act
on.

## Where it lives

- `pinneapple_systems/digital_twin/api.py` — `Twin` (the eight verbs, `capabilities()`, `Twin.build`,
  `save`/`load`) and `TwinIncomplete`, the refusal.
- `pinneapple_systems/digital_twin/twin.py` — `DigitalTwin`, the runtime half; `feed()` is the public path its
  streaming loop takes.
- `pinneapple_systems/digital_twin/builder.py` — `build_twin` and `ValidityEnvelope`: the calibrated half, its
  fitting structures (`linear`, `power_law`, `stationary_gain`) and the box it is valid inside.
- `pinneapple/twin.py` — the `pp.twin` namespace; `pp.dt` is the wider runtime (streams, monitoring, prognostics).
- Tests: `tests/test_twin_lifecycle.py` (9, the two criteria), `tests/test_digital_twin_builder.py`,
  `tests/test_digital_twin_streams_live.py`.
