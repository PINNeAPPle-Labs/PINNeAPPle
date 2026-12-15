# Requirements to a CAD part, the model never writes geometry

`pp.generate_part` turns a description into a real B-rep solid: a language model proposes a **geometry IR**, the
library validates it, the CadQuery/OpenCASCADE kernel builds it, a gate decides whether it may be called generated,
and a refusal goes back to the model as a repair request. The model chooses *which* operations and *which*
parameters; it never writes code, and nothing it says reaches the kernel unchecked.

```python
import pinneapple as pp

result = pp.generate_part(
    "a pipe 200 mm long, 60 mm outside diameter, 50 mm inside diameter, and a series of lengths from 180 to 260 mm",
    provider="anthropic", model="claude-opus-5-5",      # or llm=LLMAssist(provider="ollama", model="qwen2.5:3b")
    variants=10, out_dir="runs/pipe")

print(result.summary())        # APPROVED, volume, envelope, every rejected attempt, missing requirements, variants
print(result.artifacts)        # part_part.step / .stl, spec.json, measurements.json, report.json
print(result.verdict.to_dict())  # geometry_valid, watertight, interferences, constraints_satisfied, mesh_ready: None
print(result.missing)          # what the request did not state and the model had to assume, in its own words
```

Anthropic-compatible gateways work through `base_url` (or `PINNEAPPLE_LLM_BASE_URL` / `ANTHROPIC_BASE_URL`), which
is how an internal gateway in front of Claude is used without changing anything else:

```python
pp.generate_part(requirements, base_url="https://api.infinitemodel.app", model="claude-sonnet-5-5")
```

## The three stages, each usable alone

| Stage | API | What it decides |
|---|---|---|
| IR | `pp.generative.GeometrySpec.from_dict(answer)` | the answer is one of fifteen operations, every dimension is a number or a declared parameter, every constraint reads a measurement a build reports |
| Build | `pp.generative.compile_spec(spec)` | the kernel builds it and measures volume, area, envelope, solids, interference between components |
| Gate | `pp.generative.geometry_gate(build, spec)` | valid B-rep, a bounded solid, positive volume, no interference, and the constraints the request stated |

```python
from pinneapple_design.generative import GeometrySpec, compile_spec, geometry_gate

spec = GeometrySpec.from_dict({
    "parameters": {"od": {"value": 600, "low": 550, "high": 650}, "wall": {"value": 10}, "l": {"value": 3200}},
    "part": {"op": "cut", "parts": [
        {"op": "tube", "outer_diameter": "od",
         "inner_diameter": "2 * wall", "height": "l"},          # refused: dimensions are numbers or names
    ]},
})
```

That refusal is the design: `"2 * wall"` is not a number and not a declared parameter, so the specification is
refused with the declared names listed, and the repair prompt carries that sentence back to the model. Derived
dimensions are declared as parameters with their value and the words they came from.

## What the vocabulary covers

Sketch and solid: `box`, `cylinder`, `tube`, `sphere`, `cone`, `prism`. Booleans: `union`, `cut`, `intersect`.
Transforms: `translate`, `rotate`. Finishing: `fillet`, `chamfer`. Repetition: `linear_pattern`, `circular_pattern`
(the tube layout of a shell-and-tube exchanger is one `circular_pattern`, not 148 nodes). Paths: `sweep` carries a
circular section along a polyline or a helix — a pipe bend, a coil, a vane. `loft` joins a stack of circular or
polygonal sections, straight (`ruled`) or smooth. Assemblies: several named components, every pair checked for
interference, and `mate` places one component on another's top face instead of guessing coordinates.

```python
spec = GeometrySpec.from_dict({
    "parameters": {"wire": 6, "pitch": 40, "turns": 5},
    "components": {
        "coil": {"op": "sweep", "diameter": "wire",
                 "path": {"kind": "helix", "radius": 60, "pitch": "pitch", "turns": "turns"}},
        "nozzle": {"op": "mate", "to": "coil", "gap": 2,
                   "part": {"op": "loft", "ruled": True,
                            "sections": [{"z": 0, "diameter": 24}, {"z": 30, "diameter": 12}]}},
    },
})
```

Not in the IR today, and not approximated: arbitrary NURBS patches (a smooth `loft` is the B-spline surface it does
have), a mate that solves for several degrees of freedom at once (the one mate here is planar on z and centred in x
and y), and the model reading a drawing itself. A DXF is read by
`pinneapple_design.generative.drawing.spec_from_dxf`, which measures the file independently — contours closed,
dimensions consistent — and hands the model the numbers.

## Variants without another model call

One call designs the family; `sample_variants` walks it. Each varying parameter's range is split into `n` strata and
each stratum is visited once (Latin hypercube), deterministically from `seed`, and every variant is built and gated
by the same code as the nominal part.

```python
from pinneapple_design.generative import sample_variants, compile_spec, geometry_gate

for parameters in sample_variants(spec, 50, seed=7):
    build = compile_spec(spec, parameters=parameters)
    if geometry_gate(build, spec).approved:
        ...
```

A variant that breaks a constraint is recorded as rejected and the family keeps going; `result.variants` says which
ones passed and why the others did not.

## The repair loop

`generate_part(..., max_repair_attempts=2)` accepts three kinds of refusal and sends each back with its own text:
the IR's numbered problems, the kernel's message, or the gate's failed checks with their measured numbers. Every
attempt is kept in `result.attempts`, so a rejected specification is visible instead of lost. Nothing is returned as
generated without an approved verdict.

```python
result.attempts
# [Attempt(index=1, role='draft', status='invalid',
#          feedback="The specification was refused: part: 'length' is not a declared parameter ..."),
#  Attempt(index=2, role='repair', status='approved')]
```

## What is measured, and what is not

Volume, area, envelope, number of solids and interference volumes come from the kernel. `mesh_ready` in the
validation block is `None` on purpose: whether a part meshes is a question for a mesher, and this path has not asked
one. Export writes a genuine B-rep `STEP` and a triangle-mesh `STL` of the same solid; a STEP imported back and
measured gives the same volume to 1e-6 relative, which is what `tests/test_generative_cad.py` checks.

Install the kernel with `pip install "pinneapple[cad]"`. Without it the IR, the gate and the variants still import
and validate; only `compile_spec` refuses, with the install command in the message.

## As a queue, and as HTTP

A generation costs a model call and tens of seconds of kernel, so it is a job and not a request.
`pinneapple_design.generative.jobs` is the queue; its state is the filesystem (`job.json`, `result.json`, `out/`), so
the worker can be another process, another machine, or the small hours:

```bash
python -m pinneapple_design.generative.jobs --enqueue "a pipe 200 mm long, 60 mm OD, 50 mm ID" --variants 4
python -m pinneapple_design.generative.jobs              # the worker: one job at a time until the queue is empty
python -m pinneapple_design.generative.jobs --list        # what is queued, without generating anything
```

```python
from pinneapple_design.generative import jobs

job = jobs.enqueue("a helical coil exchanger: 320 mm shell, 16 mm coil at r=110, 8 turns", variants=2, seed=7)
jobs.drain(limit=1)                                    # or leave it to `python -m ... jobs`
record = jobs.status(job["id"])                         # queued | running | done | rejected | failed, with the result
family = jobs.enqueue_variants(job["id"], 10, seed=3)   # the approved specification, no model call
jobs.artifact_path(job["id"], "part_coil.step")         # resolves inside the job directory; `..` is refused
```

The Studio exposes the same queue over HTTP (`pinneapple-studio`): `POST /v1/cad/generate`,
`POST /v1/cad/variants` (`{"job_id": ..., "variants": n}`), `GET /v1/cad/jobs/{id}` and
`GET /v1/cad/artifacts/{id}/{name}`. The model and the endpoint are the worker's environment, never the request body.

## What it costs, measured

The kernel, not the model, is what takes the time on a real assembly. Measured on an Apple-silicon laptop with
CadQuery 2.8.0, for a shell Ø600 x 3200 mm with a twelve-tube bundle on a 200 mm pitch circle (13 solids):

| Step | Time |
|---|---|
| import CadQuery / OpenCASCADE | 12-27 s, once per process |
| build the two components and every interference boolean | 34 s |
| four variants, each built and gated | 27 s |
| the same run writing STEP/STL + `spec.json` + `report.json` with two variants | 11 s |

The IR validation that refuses a bad answer costs milliseconds, which is why the model's answer is checked before
the kernel is asked to build anything. An interference boolean is the expensive part: it is one OCC intersection per
component pair, so an assembly of many small components costs far more than the part itself.

## One run, end to end

A shell-and-coil exchanger asked for in Portuguese came back approved on the first attempt: three components (a
shell tube, a helical sweep and a nozzle placed by a mate), 9 134 744 mm³, a 320 x 320 x 880 mm envelope, three
solids, no interferences, two approved variants, 174.6 s of wall clock. The page in
[`docs/reports/generative-cad-coil/`](../reports/generative-cad-coil/index.html) draws the exported solids beside the
measurements, the gate checks and the four requirements the model recorded as assumed. It is worth reading those
four before treating an approved part as a designed one.

## The STL is as dense as the angle allows, not as dense as the length does

`export_build(..., tolerance=..., angular_tolerance=...)` and `generate_part(..., stl_tolerance=...,
stl_angular_tolerance=...)` decide the mesh. On a 16 mm helical sweep of eight turns, the angular tolerance is the one
that matters: at the default 0.1 rad the coil's STL is 15.3 MB, at 0.3 rad it is 2.1 MB, and changing the linear
tolerance from 0.05 to 0.35 moved neither number. A curved sweep tessellates around its bend; the chord length is
already smaller than either tolerance. STEP is unaffected: it carries the analytic surface, which is why an assembly
of 142 KB of STEP can hold 15 MB of STL.
