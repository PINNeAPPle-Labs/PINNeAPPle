# PINNeAPPle — a guide to start

**From a drawing to a digital twin: ten steps, each with the code that runs it.**

[Read the original PDF (15 December 2026)](PINNeAPPle-walkthrough.pdf) · [Download all ten Python scripts](PINNeAPPle-walkthrough-code.zip?raw=true) · [Full reference — 44 use cases](../usage/README.md)

Start with the development version used by these examples; the published PyPI version may lag behind.
You can use the scripts without cloning the repository separately:

```bash
python -m pip install "pinneapple[cfd] @ git+https://github.com/PINNeAPPle-Labs/PINNeAPPle.git@main" ezdxf scikit-learn
python 01_geometry.py
```

Extract the ZIP first and run the commands from its extracted directory. Use a Python version supported by PINNeAPPle. Chapter 4 requires a native CalculiX installation (or its supported container backend); see the linked solver template for setup. The chapters are independent examples, not one connected numerical simulation. A successful execution is not necessarily a passing physics verdict.

The PDF is the original dated publication. This online guide and the scripts follow the current phase templates and can be regenerated together.

| Step | Chapter | Python | Full template |
|---|---|---|---|
| 01 | [Start with the geometry](#01-geometry) | [01_geometry.py](code/01_geometry.py) | [Phase 03, block 1](../usage/03-unified-geometry-api-cad.md) |
| 02 | [Read a drawing that arrived from somewhere else](#02-check-drawing) | [02_check_drawing.py](code/02_check_drawing.py) | [Phase 03, block 2](../usage/03-unified-geometry-api-cad.md) |
| 03 | [Mesh it, and read the mesh back](#03-mesh) | [03_mesh.py](code/03_mesh.py) | [Phase 04, block 1](../usage/04-unified-mesh-api.md) |
| 04 | [Run the case, and read what the solver wrote](#04-solve) | [04_solve.py](code/04_solve.py) | [Phase 07, block 2](../usage/07-openfoam-fenicsx-calculix-end-to-end.md) |
| 05 | [Train the surrogate on that data](#05-surrogate) | [05_surrogate.py](code/05_surrogate.py) | [Phase 12, block 1](../usage/12-unified-surrogate-api.md) |
| 06 | [Put an uncertainty on the prediction](#06-uncertainty) | [06_uncertainty.py](code/06_uncertainty.py) | [Phase 20, block 3](../usage/20-uncertainty-quantification-engine.md) |
| 07 | [Verify before you sign](#07-veriphysics) | [07_veriphysics.py](code/07_veriphysics.py) | [Phase 18, block 1](../usage/18-veriphysics-end-to-end.md) |
| 08 | [Keep it alive as a digital twin](#08-digital-twin) | [08_digital_twin.py](code/08_digital_twin.py) | [Phase 25, block 1](../usage/25-unified-digital-twin-api.md) |
| 09 | [Put it behind a boundary, then deploy it](#09-deploy) | [09_deploy.py](code/09_deploy.py) | [Phase 40, block 1](../usage/40-deployment-and-serving.md) |
| 10 | [Show the result: Blender, a browser, or Unity](#10-visualization) | [10_visualization.py](code/10_visualization.py) | [Phase 29, block 1](../usage/29-blender-and-three-js-integration.md) |

## 01 Geometry

A parametric drawing that checks itself: contours closed end to end, dimensions compared with the distance they annotate, and a STEP round trip that must measure the same.

[Python file](code/01_geometry.py) · [Full example, output and explanation](../usage/03-unified-geometry-api-cad.md)

```bash
python 01_geometry.py
```

```python
import tempfile
from pathlib import Path

import cadquery as cq
import ezdxf

import pinneapple as pp

folder = Path(tempfile.mkdtemp())

# a plate, drawn by ezdxf directly: the check must not trust this file just because we wrote it
drawing = ezdxf.new()
modelspace = drawing.modelspace()
modelspace.add_lwpolyline([(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)], close=True)
modelspace.add_linear_dim(base=(0.0, -3.0), p1=(0.0, 0.0), p2=(20.0, 0.0)).render()
plate = folder / "plate.dxf"
drawing.saveas(plate)

right = pp.geometry.check_dxf(plate, expected_mm={"width": 20.0, "height": 10.0})
wrong = pp.geometry.check_dxf(plate, expected_mm={"width": 50.0, "height": 10.0})
print(right.ok, right.facts["width"], right.facts["height"], right.facts["loops"], right.facts["dimensions_checked"])
print(wrong.ok, wrong.problems)

# a solid written to STEP and read back: volume, area and face count compared with what went out
roundtrip = pp.geometry.step_roundtrip(lambda: cq.Workplane("XY").box(20.0, 10.0, 5.0), folder / "box.step")
reread = pp.geometry.check_step(folder / "box.step", reference=roundtrip.facts["before"])
print(roundtrip.ok, round(roundtrip.facts["before"]["volume"], 6), roundtrip.facts["before"]["faces"],
      roundtrip.facts["relative"], reread.ok)
```

## 02 Check Drawing

The same check the other way round: the DXF arrives with a contour that never closes and the answer names the entity, instead of a mesher failing an hour later.

[Python file](code/02_check_drawing.py) · [Full example, output and explanation](../usage/03-unified-geometry-api-cad.md)

```bash
python 02_check_drawing.py
```

```python
import tempfile
from pathlib import Path

import ezdxf

import pinneapple as pp

folder = Path(tempfile.mkdtemp())
drawing = ezdxf.new()
drawing.modelspace().add_lwpolyline([(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 9.0)], close=False)
open_plate = folder / "open.dxf"
drawing.saveas(open_plate)

report = pp.geometry.check_dxf(open_plate, expected_mm={"width": 20.0, "height": 10.0})
print(report.ok)
print(report.problems)
```

## 03 Mesh

The container and gmsh behind one name, with quality and conversion between formats, so a case does not depend on which mesher the machine happens to have.

[Python file](code/03_mesh.py) · [Full example, output and explanation](../usage/04-unified-mesh-api.md)

```bash
python 03_mesh.py
```

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp

# the container: a 4x4 structured quad mesh on the unit square, and P1 calculus on it
mesh = pp.mesh.Mesh.structured([0.0, 0.0], [1.0, 1.0], [4, 4])
u = mesh.points[:, 0] + 2.0 * mesh.points[:, 1]
print(mesh.n_points, mesh.n_cells, round(mesh.volume, 6))
print(np.round(mesh.gradient(u)[0], 6).tolist(), round(float(mesh.integrate(u)[0]), 6))

# the other direction: write a format, convert it, read it back as the library's own container
folder = Path(tempfile.mkdtemp())
written = pp.mesh.write(mesh, folder / "plate.vtu")
converted = pp.mesh.convert(written, folder / "plate.vtk")
back = pp.mesh.read(converted)
print(type(back).__name__, back.n_points, back.n_cells, pp.mesh.check(back.points, back.cells))

# quality is computed from the connectivity, so an imported mesh is judged as strictly as a generated one
points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1e-14], [5.0, 5.0]])
cells = np.array([[0, 1, 2], [0, 1, 3]])          # the first triangle is a sliver with no area
report = pp.mesh.quality(points, cells)
print(report["degenerate"], report["aspect_max"] > 1e12, report["measure_min"] < 1e-12)
print(pp.mesh.check(points, cells))
```

## 04 Solve

OpenFOAM, CalculiX and FEniCSx behind one contract of six methods, with the fields coming back in one schema and provenance naming the backend. A solver that is not installed reports blocked, never a run.

[Python file](code/04_solve.py) · [Full example, output and explanation](../usage/07-openfoam-fenicsx-calculix-end-to-end.md)

```bash
python 04_solve.py
```

```python
import tempfile
from pathlib import Path

from pinneapple_simulation.external_solvers import get_solver
from pinneapple_simulation.external_solvers.contract import SolverCase

tips = {}
with tempfile.TemporaryDirectory() as workdir:
    for name in ("calculix", "solid-fem"):
        solver = get_solver(name, workdir=Path(workdir) / name)
        solver.prepare(SolverCase.cantilever())
        solver.run()
        status = solver.wait(timeout=300.0)
        results = solver.results()
        tips[name] = results.scalars["max_displacement"]
        print(name, status.state, results.version, results.backend, sorted(results.units))

print({name: round(tip, 9) for name, tip in tips.items()}, round(abs(tips["calculix"] / tips["solid-fem"] - 1), 6))
```

## 05 Surrogate

One doorway to every registered architecture: build, train, predict, evaluate, save, load, export — the same six verbs whether the model is a Fourier operator or a graph network, and a refusal when the model cannot take your data.

[Python file](code/05_surrogate.py) · [Full example, output and explanation](../usage/12-unified-surrogate-api.md)

```bash
python 05_surrogate.py
```

```python
import tempfile
from pathlib import Path

import torch

import pinneapple as pp

# what the data is, in the terms the capability table is written in
data = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
model = pp.surrogate.build("fno2d", representation=data, in_channels=2, out_channels=1, n_modes=(4, 4))

batch = {"x": torch.zeros(2, 2, 8, 8), "y": torch.zeros(2, 1, 8, 8)}
history = model.train([batch], epochs=2, lr=1e-2)   # one mean loss per epoch
prediction = model.predict(batch)                   # a batch dict, or positional tensors
metrics = model.evaluate([batch])                   # {"loss": 0.0123, "batches": 1.0}

folder = Path(tempfile.mkdtemp())
model.save(folder / "surrogate.pt")                 # the weights and the representation beside them
restored = pp.surrogate.load(folder / "surrogate.pt")   # a file: the interface's checkpoint
scripted = model.export(folder / "surrogate.ptc")   # TorchScript, servable without this package

print([round(value, 6) for value in history], tuple(prediction.shape), metrics["batches"], restored.name,
      scripted.stat().st_size > 0)
```

## 06 Uncertainty

A model someone else trained — no dataset, no wrapper, no record — behind the same framework: conformal intervals, coverage measured, and a verdict that refuses when the lower bound is under the level asked.

[Python file](code/06_uncertainty.py) · [Full example, output and explanation](../usage/20-uncertainty-quantification-engine.md)

```bash
python 06_uncertainty.py
```

```python
import numpy as np
import torch
from torch import nn

from pinneapple_analysis.uncertainty.external import MissingIngredient, external_uq


class Net(nn.Module):                      # two hidden layers and dropout, no library base class
    def __init__(self) -> None:
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(3, 16), nn.Linear(16, 16), nn.Linear(16, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.drop(torch.tanh(self.fc2(torch.tanh(self.fc1(x))))))


def truth(X: np.ndarray) -> np.ndarray:
    return np.sin(X[:, :1]) + 0.5 * X[:, 1:2] ** 2


rng = np.random.default_rng(0)
X_train, X_cal = rng.uniform(-1.0, 1.0, (200, 3)), rng.uniform(-1.0, 1.0, (200, 3))
y_train, y_cal = (truth(X) + rng.normal(0.0, 0.15, (200, 1)) for X in (X_train, X_cal))

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=0.02)
Xt, yt = torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.float32)
for _ in range(300):                       # the training the package never sees -- only the weights arrive
    opt.zero_grad()
    torch.mean((net(Xt) - yt) ** 2).backward()
    opt.step()
net.eval()

uq = external_uq(net, method="conformal", X_cal=X_cal, y_cal=y_cal, level=0.9)
out = uq.predict(X_cal)
print(out.value.shape, out.std.shape, round(float(np.mean(out.std)), 4))
report = uq.assess(X_cal, y_cal)
print(report.coverage["nominal"], report.coverage["empirical"], round(report.coverage["lower_bound"], 3))
print(report.verdict["status"], "|", report.verdict["reasons"][0])

try:
    external_uq(net, method="conformal", level=0.9)
except MissingIngredient as refusal:
    print("refused:", str(refusal)[:88])
```

## 07 Veriphysics

Verification, validation and application acceptance, stage by stage, each stage reporting what it could and could not decide. A check that did not run is NOT RUN, never a pass.

[Python file](code/07_veriphysics.py) · [Full example, output and explanation](../usage/18-veriphysics-end-to-end.md)

```bash
python 07_veriphysics.py
```

```python
from pinneapple_veriphysics.stage_gates import PROGRAM_VOCABULARY, coverage, ungated

print(len(coverage()), "stages, ungated:", ungated())
for row in coverage():
    print(f"  {row['stage']:<13} {row['gate']}")
print("ERROR ->", PROGRAM_VOCABULARY["ERROR"])
print("NOT RUN ->", PROGRAM_VOCABULARY["NOT RUN"])
```

## 08 Digital Twin

The state, the prediction and the assimilation in one object: observations arrive, the state moves, and the history it keeps is what the next step reads.

[Python file](code/08_digital_twin.py) · [Full example, output and explanation](../usage/25-unified-digital-twin-api.md)

```bash
python 08_digital_twin.py
```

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

## 09 Deploy

A request is checked against the fields, their units and the fitted envelope, and comes back as one of four outcomes — answered, fallback to the solver, abstained, rejected. A wrong unit is refused, never converted quietly, and an abstention cannot carry a number.

[Python file](code/09_deploy.py) · [Full example, output and explanation](../usage/40-deployment-and-serving.md)

```bash
python 09_deploy.py
```

```python
import json
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_analysis.uncertainty.applicability import ApplicabilityDomain
from pinneapple_analysis.uncertainty.prediction import GuardedPredictor


class PullHead:
    """y = 2 x with a proportional deviation: small enough that the answers are checkable by hand."""

    level, name = 0.9, "bar-pull"

    def mean_std(self, X):
        x = np.asarray(X, float)[:, 0]
        return 2.0 * x, 0.05 * np.abs(x) + 0.01


def solver(X):
    """The high-fidelity answer the model falls back to: the same 2 x, at the cost of a run."""
    return 2.0 * np.asarray(X, float)[:, 0]


folder = Path(tempfile.mkdtemp())
trail = folder / "audit.jsonl"
domain = ApplicabilityDomain.fit(np.linspace(1.0, 10.0, 40).reshape(-1, 1), names=["length"])
boundary = pp.deploy.ServingBoundary(
    GuardedPredictor(PullHead(), domain, solver=solver, audit_path=str(trail)),
    pp.deploy.InputSchema((pp.deploy.Field("length", "m", low=0.1, high=10.0),), name="bar"),
    output_unit="N", name="bar-pull")

for answer in boundary.predict_many([{"length": 2.0}, {"length": 0.5}, {"length": 20.0},
                                     {"length": {"value": 2000.0, "unit": "mm"}}]):
    print(answer.outcome, answer.source, None if answer.value is None else round(answer.value, 3), answer.problems)

print(json.loads(trail.read_text().splitlines()[0])["action"])

without_solver = pp.deploy.ServingBoundary(
    GuardedPredictor(PullHead(), domain),
    pp.deploy.InputSchema((pp.deploy.Field("length", "m", low=0.1, high=10.0),), name="bar"), output_unit="N")
outside = without_solver.predict({"length": 0.5})            # inside the schema, outside the fitted envelope
print(outside.outcome, round(outside.distance, 4), outside.value)
```

## 10 Visualization

Ways out of the library into a viewer — a Blender scene, a self-contained Three.js page and a Unity project — carrying the field and the palette, so a figure is a file someone else can open rather than a screenshot.

[Python file](code/10_visualization.py) · [Full example, output and explanation](../usage/29-blender-and-three-js-integration.md)

```bash
python 10_visualization.py
```

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_tools.visualization.studio.scene import Scene, Surface, read_gltf
from pinneapple_tools.visualization.studio.web import web_viewer

n = 12
x, y = np.linspace(0.0, 2.0, n), np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x, y, indexing="ij")
vertices = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
faces = []
for i in range(n - 1):                                  # a triangulated plate on [0, 2] x [0, 1]
    for j in range(n - 1):
        a = i * n + j
        b, c, d = a + 1, a + n, a + n + 1
        faces += [[a, b, d], [a, d, c]]
field = np.cos(2.5 * X.ravel()) * Y.ravel()

scene = Scene([Surface("plate", vertices, np.asarray(faces, dtype=np.int64), "copper",
                       fields={"pressure": field})])
folder = Path(tempfile.mkdtemp())

page = web_viewer(scene, str(folder), single_file=True, filename="view.html")   # one file, three.js inlined
print(pp.visualize.verify(page, expect={"pressure": "pressure"}).facts["has_three"])

glb = folder / "plate.glb"
glb.write_bytes(scene.to_glb())
check = pp.visualize.verify(glb)
print(check.ok, check.facts["n_vertices"], [sorted(span) for span in check.facts["extent"]])
print([surface.name for surface in read_gltf(str(glb))])       # the library reads its own export back
```
