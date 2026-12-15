# PINNeAPPle, one use case at a time

A usage guide for the whole library: one case per page, the code that uses it, the output you should see, and
where the code lives. Every Python block here was **executed** before it was written down — the checker in
`scripts/program/usage_check.py` runs all of them and fails when the code moves and the documentation does not.

44 use cases · 78 blocks run on this machine · none declares software this machine does not have

The templates are the source: one file per phase in this directory. This README and the PDF are both built
from them, so an edit to a template reaches all three.

```bash
python scripts/program/usage_check.py                   # run every template
python scripts/program/usage_check.py --list            # what each one needs
python scripts/program/usage_guide.py --readme          # rebuild this file
python scripts/program/usage_guide.py --out guide.pdf   # the whole set as one document
```

A block that declares software — OpenFOAM, FEniCSx, CalculiX, Blender, a GPU — is marked with
`<!-- requires: … -->` above itself and is reported as not run rather than as a pass.

## How the library is laid out

The 48 packages, in nine folders: the same tree the repository's front page shows and
`docs/architecture/module_map.md` holds, with the rules behind the grouping. A module's folder is where a
reader looks first; the import path does not change, and `pp.advanced.<alias>` reaches every one of them
from the top-level package.

```
PINNeAPPle
│
├── Problems and physics
│   ├── pinneapple_core            Field, Mesh, Domain, Geometry: shared primitives
│   ├── pinneapple_physics         PDE specs and presets, PINN compiler, SymPy → autograd, closed forms, adaptive
│   │                              ensembles, physics audit (assumptions, routing, failure attribution), ERA5
│   │                              weather forecasting, accretion and GR ray tracing
│   ├── pinneapple_presets         industrial problems already set up, solved and validated
│   ├── pinneapple_problemdesign   plain-language problem → PDE spec (elicitation, knowledge base, codegen)
│   ├── pinneapple_science         experiments by area of science, at research level
│   ├── pinneapple_condense        adaptive physics condensation: a reduced model that keeps the physics
│   └── pinneapple_query           a physical quantity at a stable reference, under conditions, to an accuracy
│
├── Models and training
│   ├── pinneapple_neural          SIREN, FNO, DeepONet, AFNO, MeshGraphNet, transformers, recurrent, reservoir,
│   │                              ROMs; trainers (DDP, causal, two-phase); predictors; operator-framework bridge
│   ├── pinneapple_adaptation      transfer learning and meta-learning (MAML, Reptile) across PDE families
│   ├── pinneapple_estimators      one contract for every model that is not a field surrogate
│   ├── pinneapple_quantum         variational quantum circuits with PDE losses (VQ-PINN), simulators, hardware
│   └── pinneapple_worldmodel      a physics foundation model trained across domains, and its data factory
│
├── Simulation and design
│   ├── pinneapple_simulation      FEM, FDM, FVM, spectral, SPH, LBM, MPM; OpenFOAM, FEniCS, CalculiX, FMU bridges
│   ├── pinneapple_systems         time series, co-simulation graphs, digital twins (EKF/EnKF), process components
│   ├── pinneapple_design          SDF/CSG geometry, aero (VLM, airliner), thermal (heat sinks), qualitative
│   │                              preview, adjoint, Bayesian and evolutionary optimisation
│   └── pinneapple_industrial      engineering models and decision acceleration on the library's own solvers
│
├── Trust, verification and decisions
│   ├── pinneapple_analysis        uncertainty, validation, verification, inverse problems, data assimilation,
│   │                              state estimation, trust and cost
│   ├── pinneapple_veriphysics     Decision Record, evidence report, applicability map, robustness, recommendation,
│   │                              physics-residual detection of manipulated sensor data
│   ├── pinneapple_check           a physics linter for CI
│   ├── pinneapple_decision        probabilistic decision layer: which experiment next, under hard constraints,
│   │                              learning only from verified results
│   ├── pinneapple_reason          the chain of whys of an engineering design, computed
│   └── pinneapple_security        manifests, signatures, provenance (in-toto/SLSA), SBOM, audit trail, privacy
│
├── Data and knowledge
│   ├── pinneapple_data            datasets, CAE mesh and field I/O, simulation metadata, preflight, lineage
│   ├── pinneapple_perception      physics from images, video and audio (PIV, geometry, modal frequencies)
│   ├── pinneapple_pdb             physics database: templates, shards, derived quantities, benchmarks
│   ├── pinneapple_catalog         what the library knows about, with sources
│   └── pinneapple_atlas           public scientific knowledge, and how much of it the library covers
│
├── Visualisation and apps
│   ├── pinneapple_twin3d          3D digital twins in the browser (glTF/USD), OpenFOAM scenes, scans
│   ├── pinneapple_blender         fields and trajectories to Blender, Cycles renders
│   ├── pinneapple_tools           plots, model export (ONNX, TorchScript), HPO, benchmark suite, sandboxes
│   ├── pinneapple_app             web app for benchmarking models on physics problems
│   └── pinneapple_studio          the Studio: HTTP API and CLI over the same catalogue
│
├── Ways in: words, agents and speculative studies
│   ├── pinneapple_mcp             the library as an MCP server: solve, benchmark and validate from any agent
│   ├── pinneapple_llm             LLM-drafted pipelines gated by a physics guardrail
│   ├── pinneapple_advisor         a problem in words in, a study pipeline out, as a process diagram
│   ├── pinneapple_intent          a sentence in, a verified and replayable physics study out
│   └── pinneapple_futures         speculative physics and engineering studies
│
├── Running and operating
│   ├── pinneapple_lab             experiment runner and database: runs, checks, code, datasets, HTML catalogue
│   ├── pinneapple_arena           YAML-driven multi-model benchmarks (80+ architectures)
│   ├── pinneapple_autolab         the autonomous lab: an agent that manages evidence to make decisions
│   ├── pinneapple_orchestration   Prefect pipelines
│   ├── pinneapple_flow            engineering flows as typed node graphs, planned from a description
│   ├── pinneapple_pipeline        the surrogate-model pipeline behind `pp.surrogate`
│   └── pinneapple_plugins         third-party solvers, models, benchmarks and adapters, registered from outside
│
└── Platform and distribution
    ├── pinneapple_registry        self-hosted model and dataset registry, experiment tracking
    ├── pinneapple_hub             push_to_hub / from_pretrained with model cards
    ├── pinneapple_stability       what is stable, what is experimental, and what that promises
    └── pinneapple_integrations    backends from other tools
```

`pinneapple_models`, `pinneapple_solvers` and `pinneapple_train` are compatibility aliases of the modules
above. Each use case below ends with **Where it lives**, which gives the module and the file its code is in.

## Contents

| Phase | Use case | What it answers |
| --- | --- | --- |
| [01](#01--infrastructure-audit) | Infrastructure audit | the state of the program as a file that is checked, not as memory |
| [02](#02--unified-domain-api) | Unified Domain API | the domain, the coordinate systems and the interface between subdomains, in one place |
| [03](#03--unified-geometry-api-cad) | Unified Geometry API (CAD) | CAD geometry with a drawing check: closed contours, dimensions and a STEP round trip |
| [04](#04--unified-mesh-api) | Unified Mesh API | meshing: the container and gmsh behind one name, with quality and conversion between formats |
| [05](#05--unified-problem-specification) | Unified Problem Specification | the problem specification, refused before it runs when it contradicts itself or is underdetermined |
| [06](#06--unified-solver-api) | Unified Solver API | one result contract for a classical, a neural and an external solver, with cancel and checkpoint |
| [07](#07--openfoam-fenicsx-and-calculix-end-to-end) | OpenFOAM, FEniCSx and CalculiX end to end | OpenFOAM, FEniCSx and CalculiX end to end, and BLOCKED when the backend is not installed |
| [08](#08--numerical-and-algebraic-methods) | Numerical and algebraic methods | linear algebra and numerical families: LU, QR, Cholesky, CG, GMRES, BiCGSTAB, and what each requires |
| [09](#09--automatic-solver-selection) | Automatic solver selection | solver selection from the specification and from what this machine actually has |
| [10](#10--unified-dataset-api) | Unified Dataset API | the physical dataset as a schema, with its seven gates and the formats this installation reads |
| [11](#11--parametric-simulation-factory) | Parametric simulation factory | the parametric factory: DOE to solver to study dataset, with a measured budget |
| [12](#12--unified-surrogate-api) | Unified Surrogate API | one doorway to 107 architectures: build, train, predict, evaluate, save, load, export |
| [13](#13--architecture-capability-registry) | Architecture capability registry | the capability registry: what each architecture accepts, measured rather than declared |
| [14](#14--multi-architecture-benchmark) | Multi-architecture benchmark | comparing architectures with seeds and verification gates |
| [15](#15--autosurrogate-and-hpo) | AutoSurrogate and HPO | automatic search over architecture and hyperparameters inside a declared budget |
| [16](#16--loss-factory) | Loss factory | the loss factory: PDE, boundary, energy and symmetry terms, and the balancer |
| [17](#17--data-splitting-and-generalization) | Data splitting and generalization | data splits without leakage: by parameter, by time, by fidelity, and the operating domain |
| [18](#18--veriphysics-end-to-end) | VeriPhysics end to end | VeriPhysics: numerical verification, model validation and application acceptance, stage by stage |
| [19](#19--universal-external-model-adapter) | Universal external model adapter | a universal adapter for an external model, and the interface it has to meet |
| [20](#20--uncertainty-quantification-engine) | Uncertainty quantification engine | uncertainty quantification: ensembles, MC dropout, conformal |
| [21](#21--uncertainty-calibration-and-propagation) | Uncertainty calibration and propagation | calibrating and propagating uncertainty up to the quantity the client reads |
| [22](#22--unified-inverse-api) | Unified inverse API | parameter and field inversion behind one API |
| [23](#23--automatic-inverse-method-selection) | Automatic inverse method selection | automatic choice of the inverse method, with the reason for each candidate |
| [24](#24--inverse-design-and-optimization) | Inverse design and optimization | inverse design and optimization over the surrogate |
| [25](#25--unified-digital-twin-api) | Unified Digital Twin API | the digital twin: state, prediction and assimilation in one object |
| [26](#26--data-assimilation-and-sensor-integration) | Data assimilation and sensor integration | data and sensor assimilation, including a sensor that arrives out of order |
| [27](#27--hierarchical-and-multiphysics-twins) | Hierarchical and multiphysics twins | hierarchical and multiphysics twins |
| [28](#28--unified-visualization-api) | Unified visualization API | visualisation: the field, a solution comparison, and what this installation can render |
| [29](#29--blender-and-threejs-integration) | Blender and Three.js integration | Blender and Three.js from the same scene |
| [30](#30--automated-report-engine) | Automated report engine | the report with its evidence: every number traceable to its source |
| [31](#31--model-registry-and-inference-api) | Model registry and inference API | the model registry and the inference API |
| [32](#32--pinneapple-studio-integration) | PINNeAPPle Studio integration | PINNeAPPle Studio consuming the library without reimplementing anything |
| [33](#33--multiphysics-coupling-engine) | Multiphysics coupling engine | multiphysics coupling: ports, components and the system that closes them |
| [34](#34--engineering-knowledge-engine) | Engineering knowledge engine | the engineering knowledge engine: what the library knows about the case |
| [35](#35--design-space-exploration) | Design space exploration | design-space exploration |
| [36](#36--active-learning-and-multi-fidelity) | Active learning and multi-fidelity | active learning and multifidelity |
| [37](#37--workflow-orchestration) | Workflow orchestration | workflow orchestration |
| [38](#38--distributed-computing) | Distributed computing | distributed compute: local, shell and ssh targets, with availability measured before use |
| [39](#39--continual-learning-and-model-lifecycle) | Continual learning and model lifecycle | continual learning and the model lifecycle |
| [40](#40--deployment-and-serving) | Deployment and serving | serving: the input schema, a wrong unit refused, and the four answers of a boundary |
| [41](#41--engineering-asset-registry) | Engineering asset registry | the engineering asset registry |
| [42](#42--engineering-component-library) | Engineering component library | the engineering component library (pipe, exchanger, pressure profile) |
| [43](#43--experimental-validation-and-metrology) | Experimental validation and metrology | experimental validation and metrology |
| [44](#44--scientific-discovery) | Scientific discovery | scientific discovery: EDL, SINDy, PDE-FIND and the dimensional test |

## 01 · Infrastructure audit

**What it answers.** The state of the program as a file that is checked, not as memory.

The program's state is a file, not a memory: `docs/program/status.json` carries the 44 phases, their dependencies, their acceptance criteria and the evidence behind each one, and `scripts/program_status.py` refuses a file that contradicts itself. Use this when you need to know what actually works before building on it.

```python
import json
import subprocess
import sys
from pathlib import Path

status = json.loads(Path("docs/program/status.json").read_text())
print(status["program"], "—", len(status["phases"]), "phases")

complete = [phase["id"] for phase in status["phases"] if phase["status"] == "complete"]
verified = sum(1 for phase in status["phases"] for item in phase["acceptance"] if item["verified"])
total = sum(len(phase["acceptance"]) for phase in status["phases"])
print(f"{len(complete)} complete, {verified}/{total} criteria verified")

# the file checks itself: dependency cycles, a complete phase carrying blockers, an unverified criterion with no reason
print(subprocess.run([sys.executable, "scripts/program_status.py", "--check"],
                     capture_output=True, text=True).stdout.strip())
```

**What to expect.** `PINNeAPPle program — 44 phases`, then how many phases are complete and the share of criteria that carry evidence, then `STATUS OK: 44 phases, …`. A `--check` that exits non-zero is the point of the file: a phase marked complete while a criterion is unverified, or a dependency that does not exist, stops the check.

**Where it lives**

- `docs/program/status.json` — the state, with `file:line` evidence behind every verified criterion.
- `scripts/program_status.py --check` — the gate over that file.
- `docs/program/ROADMAP.md`, `docs/program/DUPLICATION.md`, `docs/program/UNWORKED_EVIDENCE.md` — the narrative, the eight duplications met while working the program and their verdicts, and the evidence for what is not yet worked.
- `scripts/program_report.py --out … --publish <site>` — the same state as a PDF.

*Template: [01-infrastructure-audit.md](01-infrastructure-audit.md)*

## 02 · Unified Domain API

**What it answers.** The domain, the coordinate systems and the interface between subdomains, in one place.

`pp.domain` gives you the region a problem is posed on, the frame its operators are written in, and the surface two subdomains meet across. It is a door onto `pinneapple_core`, not a second implementation: `pp.domain.Domain is pinneapple_core.domain.Domain`, so an object built through the public namespace passes every `isinstance` check inside the solvers. Reach for it when you are about to mesh, sample or solve, and want the object you hand the solver to be the one the solver checks for.

```python
import numpy as np

import pinneapple as pp
from pinneapple_core.domain import Domain as CoreDomain
from pinneapple_core.interfaces import check

# the door, not a copy
region = pp.domain.Domain([0.0, 0.0], [1.0, 1.0])
print("same class:", pp.domain.Domain is CoreDomain, "| inside:", region.contains([[0.5, 0.5]])[0],
      "| volume:", region.volume())

# named boundary parts: a boundary condition names a tag, not a set of coordinates
walls = pp.geometry.Geometry(region, boundaries={"inlet": lambda p: p[:, 0] < 1e-9,
                                                 "outlet": lambda p: p[:, 0] > 1.0 - 1e-9})
print("tags:", list(walls.tag(np.array([[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]]))))

# the frame the operator is written in: the scale factors are a function of the point, not a constant
pipe = pp.domain.CoordinateSystem.cylindrical(name="pipe")
print("frame:", pipe.coordinates, [round(float(h), 6) for h in pipe.scale_factors([2.0, 0.0, 0.0])],
      pipe.to_cartesian([[1.0, 0.0, 0.0]]).tolist())

# the surface between two subdomains, and the passes that refuse a no-op
face = pp.domain.Interface("fluid", "solid", fields=("T",), kind="flux",
                           tags={"fluid": "wall", "solid": "hot"})
print("interface:", face.describe(), "| problems:", check([face], ["fluid", "solid"]))
print("unjoined side:", check([face], ["fluid"]))
try:
    pp.domain.Interface("fluid", "fluid", fields=("T",))
except ValueError as refusal:
    print("refused:", refusal)
```

**What to expect.** ``` same class: True | inside: True | volume: 1.0 tags: ['inlet', '', 'outlet'] frame: ('r', 'theta', 'z') [1.0, 2.0, 1.0] [[1.0, 0.0, 0.0]] interface: fluid <-> solid over T (flux; fluid:wall, solid:hot) | problems: [] unjoined side: ["interface 'fluid' <-> 'solid' names subdomain 'solid', which the problem does not declare (it has ['fluid'])"] refused: an interface joins two different subdomains; both sides are 'fluid'. A surface inside one region is a boundary condition, not an interface. ```

**Where it lives**

- `pinneapple/domain.py` — the namespace (`Domain`, `CoordinateSystem`, `Interface`, resolved lazily).
- `pinneapple/geometry.py` — `Geometry` (a `Domain` with named boundary parts) and the CSG primitives.
- `pinneapple_core/domain.py`, `pinneapple_core/geometry.py` — the region and its tags.
- `pinneapple_core/coordinate_systems.py` — the three orthogonal frames, `to_cartesian`/`from_cartesian`, `scale_factors`, `jacobian_determinant`.
- `pinneapple_core/interfaces.py` — `Interface`, `check`, the three condition kinds.
- Tests: `tests/test_unified_namespaces.py`, `tests/test_domain_frames.py`.

*Template: [02-unified-domain-api.md](02-unified-domain-api.md)*

## 03 · Unified Geometry API (CAD)

**What it answers.** CAD geometry with a drawing check: closed contours, dimensions and a STEP round trip.

A drawing or a solid read back and **measured**, independently of the code that wrote it. `pp.geometry` binds the CSG primitives and `pinneapple_core.Geometry` (a region with named boundary parts); the verification half comes from `pinneapple_design.drawing_checks`, which parses the file with `ezdxf` and `cadquery` — packages nothing in this repository wrote. Reach for it when a drawing or a STEP file has to be *checked* rather than produced: a DXF that opens is not a drawing that is right, and a STEP that appears is not a solid that survived the write.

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

**What to expect.** ``` True 20.0 10.0 1 1 False ['width is 20 mm, the drawing was asked for 50 mm'] True 1000.0 6 {'volume': 0.0, 'area': 0.0} True ```

**Where it lives**

- `pinneapple_design/drawing_checks.py` — `check_dxf`, `check_step`, `step_roundtrip`, `DrawingCheck`.
- `pinneapple/geometry.py` — the namespace, plus `CSGRectangle`/`CSGCircle`/`CSGUnion`/`CSGDifference`/ `CSGIntersection`/`CSGPolygon` from `pinneapple_design.geometry`.
- `pinneapple_core/geometry.py` — `Geometry` (a `Domain` with named boundary parts) and its simple mesher.
- `pinneapple_llm/cad_*` — requirements-to-DXF (PR #3547). Its example, `examples/requirements_to_dxf.py`, needs a live multimodal endpoint (`CAD_API_KEY`, `CAD_BASE_URL`, `CAD_MODEL`) and is not exercised here.
- Tests: `tests/test_drawing_checks.py` (10), `tests/test_requirements_to_dxf.py`, `tests/test_cad_quality_and_solid.py`.

*Template: [03-unified-geometry-api-cad.md](03-unified-geometry-api-cad.md)*

## 04 · Unified Mesh API

**What it answers.** Meshing: the container and gmsh behind one name, with quality and conversion between formats.

Two things share the word *mesh* and `pp.mesh` binds both, because confusing them silently is how a solver is handed the wrong object: **`Mesh`** is the container (`pinneapple_core.mesh.Mesh`: points, cells, and the exact P1 operators `gradient`, `integrate`, `interpolate`), and **`generate_mesh`** is the gmsh mesher that writes files (`pinneapple_design.geometry.mesh.generate`). Beside them sits the other direction — `read`, `write`, `convert`, `quality`, `check` over `pinneapple_core.mesh_io` — so a mesh that arrives as a file is judged as strictly as one this library made.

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

**What to expect.** ``` 25 32 1.0 [[1.0, 2.0]] 1.5 Mesh 25 32 [] 1.0 True True ['1 cell(s) have no area: the smallest measure is 5.000e-15'] ```

**Where it lives**

- `pinneapple/mesh.py` — the namespace: `Mesh`, `generate_mesh`, `Mesh2D`/`Mesh3D`/`MeshData`, `formats`, `read`, `write`, `convert`, `quality`, `check`.
- `pinneapple_core/mesh.py` — `Mesh`, the P1 operators, `boundary_facets`, `locate`, `interpolate`.
- `pinneapple_core/mesh_io.py` — the nine formats, the `_container` disambiguation (a planar mesh is 2-D, triangles in space are a surface), `quality`, `check`.
- `pinneapple_design/geometry/mesh/generate.py` — the gmsh mesher: sizing field, local refinement, prism boundary layers, SICN and gamma per element.
- Tests: `tests/test_mesh_io.py`, `tests/test_unified_namespaces.py`.

*Template: [04-unified-mesh-api.md](04-unified-mesh-api.md)*

## 05 · Unified Problem Specification

**What it answers.** The problem specification, refused before it runs when it contradicts itself or is underdetermined.

A case described once, in one vocabulary, and **checked before anything expensive starts**. `pp.problem` is the door onto `pinneapple_core.ontology` (axes with units, fields, materials, `extra="forbid"`), and it carries the two passes that decide whether a specification is solvable as written: `check`/`require_consistent` (a self-contradictory case) and `analyse`/`require_identifiable` (a field nothing determines). Both run inside `pp.solve` as a precondition, so a wrong spec is a refusal with reasons and not a training run that converges to the wrong answer. `pp.equations` binds the symbolic compiler that turns the equation text into residuals.

```python
import dataclasses

import pinneapple as pp
from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec

wall = ConditionSpec(name="wall", kind="dirichlet", fields=("T",), selector_type="tag",
                     selector={"tag": "wall"}, value_fn=lambda points: 0.0, weight=1.0)
spec = ProblemSpec(name="bar, steady conduction", dim=2, coords=("x", "y"), fields=("T",),
                   pde=PDETermSpec(kind="laplace", fields=("T",), coords=("x", "y")),
                   conditions=(wall,), domain_bounds={"x": (0.0, 1.0), "y": (0.0, 1.0)})

print("consistent:", pp.problem.check(spec), "| well posed:", pp.problem.analyse(spec).well_posed)

# the same case with the condition attached to a field the problem does not solve for
orphaned = dataclasses.replace(spec, conditions=(dataclasses.replace(wall, fields=("q",)),))
print(pp.problem.analyse(orphaned).describe())
for finding in pp.problem.check(orphaned):
    print(finding.severity, "|", finding.message[:88])
try:
    pp.problem.require_identifiable(orphaned)
except pp.problem.UnderDetermined as refusal:
    print("refused:", type(refusal).__name__)
```

```python
import pinneapple as pp

case = pp.problem.PhysicalSystem(
    name="plate, forced convection",
    domain=pp.problem.Domain(axes=[pp.problem.Axis(name="x", unit="m", bounds=(0.0, 1.0))]),
    fields=[pp.problem.Field(name="T", unit="K", axes=["x"], role="solution")],
    materials=[pp.problem.Material(name="steel", properties={"k": 45.0}, units={"k": "W/(m*K)"})],
)
print(case.name, [field.name for field in case.fields], case.materials[0].properties["k"])

try:
    pp.problem.PhysicalSystem(
        name="plate", domain=pp.problem.Domain(axes=[pp.problem.Axis(name="x", unit="m", bounds=(0.0, 1.0))]),
        fields=[pp.problem.Field(name="T", unit="K", axes=["z"], role="solution")])
except Exception as refusal:
    print("refused:", str(refusal).splitlines()[1].strip())
```

**What to expect.** ``` consistent: [] | well posed: True under-determined: T warning | names 'q', which is not a declared field (T): a flux, a coefficient or a ref warning | 'T' is solved for by the PDE and no condition names it; legal for a coupled sys refused: UnderDetermined ```

**Where it lives**

- `pinneapple/problem.py` — the namespace: the thirteen ontology concepts, `check`, `require_consistent`, `analyse`, `require_identifiable`, `UnderDetermined`, `InconsistentProblem`.
- `pinneapple_core/ontology.py` — `Domain`, `Axis`, `Field`, `Parameter`, `Material`, `PhysicalSystem`, `from_problem_spec`.
- `pinneapple_physics/pde_environment/consistency.py` — the before-execution pass: errors block, warnings do not.
- `pinneapple_physics/pde_environment/identifiability.py` — the coupling graph, `Component`, `Identifiability`.
- `pinneapple_physics/pde_environment/spec.py`, `conditions.py` — `ProblemSpec`, `PDETermSpec`, `ConditionSpec`.
- `pinneapple/equations.py` — `SymbolicPDE`, `DirichletBC`/`NeumannBC`/`PeriodicBC`/`HardBC`, `pde_from_sympy`, `auto_residual` (a restricted grammar, never `eval`).
- Tests: `tests/test_identifiability.py`, `tests/test_problem_consistency.py`, `tests/test_namespace_facades.py`.

*Template: [05-unified-problem-specification.md](05-unified-problem-specification.md)*

## 06 · Unified Solver API

**What it answers.** One result contract for a classical, a neural and an external solver, with cancel and checkpoint.

`pp.solve(problem, method)` returns a **`Solution`, and a `Solution` is a callable plus the problem it solved** — not a dictionary of fields. That one decision is what lets `pp.compare` put a finite-element answer and an analytic one on the same points and compute the same metric: the shared thing is `predict_fn`. On top of it sit two contracts the phase actually adds: `pinneapple_physics.result_contract` (what every result carries, checked) and `pinneapple_physics.execution` (a long run that can be cancelled, budgeted and checkpointed instead of lost).

```python
import numpy as np

import pinneapple as pp
from pinneapple_physics.result_contract import check, describe

problem = pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01)
analytic = pp.solve(problem, "analytic")
print(pp.list_methods(), analytic.method, analytic.kind, check(analytic))
print(describe(analytic))

# a solution is a callable at the coordinates the problem declares
x = np.linspace(0.0, 1.0, 5)
print(np.round(np.asarray(analytic.predict_fn(np.column_stack([x, np.full_like(x, 0.1)]))), 6).tolist())

# two methods, one reference, one table of metrics
comparison = pp.compare(problem, ["analytic", "reference"], n_points=256)
for row in comparison.rows:
    print(row["method"], row["status"], round(row["metrics"]["relative_l2"]["u"], 6))
```

```python
from pinneapple_physics.execution import Token, run

token = Token()


def iterate(control):
    total = 0.0
    for step in range(10_000):
        control.check()                       # the whole contract with run(): one poll per iteration
        total += step
        if step % 100 == 0:
            control.save({"step": step, "total": total})
        if step == 250:
            token.cancel("enough")
    return total


outcome = run(iterate, timeout=5.0, token=token)
print(outcome.status, outcome.value, len(outcome.checkpoints), outcome.checkpoints[-1])
print(outcome.resumable, type(outcome.error).__name__, outcome.error)
```

**What to expect.** ``` ['analytic', 'exact', 'external', 'fem', 'pinn', 'reference'] analytic analytic {'missing': [], 'empty': []} analytic: carries every attribute the result contract names. [[-0.0], [-0.860124], [-0.947414], [-0.566328], [-0.0]] analytic ok 0.022427 reference ok 0.0 ```

**Where it lives**

- `pinneapple_physics/solving.py` — `solve`, `compare`, `Solution`, `MethodNotAvailable`, the `analytic`/`exact`/ `external`/`fem`/`pinn`/`reference` methods behind `pp.list_methods()`.
- `pinneapple_physics/result_contract.py` — `CONTRACT`, `OPTIONAL`, `check`, `satisfied`, `describe`.
- `pinneapple_physics/execution.py` — `Token`, `Control`, `Outcome`, `run`, the four statuses.
- `pinneapple/__init__.py` — `solve`, `compare`, `list_methods`, `register_method`, `Solution`.
- Tests: `tests/test_result_contract_and_namespaces.py`, `tests/test_execution_control.py`.
- The contract is *checked*, not *enforced*: no solver inherits from it, so a new method can still ship without it. That is the state recorded in `docs/program/status.json` (phase 06, `remaining`).

*Template: [06-unified-solver-api.md](06-unified-solver-api.md)*

## 07 · OpenFOAM, FEniCSx and CalculiX end to end

**What it answers.** OpenFOAM, FEniCSx and CalculiX end to end, and BLOCKED when the backend is not installed.

One contract, six methods, eleven backends. `pinneapple_simulation.external_solvers` puts a solver behind `check_environment` / `prepare` / `run` / `wait` / `results` / `cancel`, so a neutral `SolverCase` goes into any of the eleven registered backends — OpenFOAM, CalculiX, FEniCSx, SU2, Elmer, MOOSE and MBDyn, three commercial solvers, and the in-process hexahedral FEM — and the fields come back in one schema with provenance naming the backend and its version. Use it when a case has to run in a real solver and the result has to be *read*, not assumed. A backend that is not installed is reported **blocked with the probe's own words** — never as a run that produced numbers.

```python
import glob
import os

from pinneapple_simulation.external_solvers import get_solver

# OpenFOAM on this machine is the Homebrew cask: its environment is a bashrc inside the app, not something on PATH
bashrc = os.environ.get("FOAM_BASHRC") or next(
    iter(glob.glob("/Applications/OpenFOAM-*.app/Contents/Resources/etc/bashrc")), None)

for name, options in (("openfoam", {"bashrc": bashrc}), ("calculix", {}), ("fenicsx", {})):
    report = get_solver(name, **options).check_environment()
    print(f"{name:<9} {report.ok!s:<5} {report.version or '-':<7} {report.why()[:60]}".rstrip())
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

```python
import glob
import os
import tempfile
from pathlib import Path

from pinneapple_core.workflows.templates import CASES_DIR
from pinneapple_simulation.external_solvers import get_solver
from pinneapple_simulation.external_solvers.contract import SolverCase

bashrc = os.environ.get("FOAM_BASHRC") or next(
    iter(glob.glob("/Applications/OpenFOAM-*.app/Contents/Resources/etc/bashrc")), None)

with tempfile.TemporaryDirectory() as workdir:
    flow = get_solver("openfoam", workdir=Path(workdir) / "foam", bashrc=bashrc)
    report = flow.check_environment()
    if report.ok:
        flow.prepare(SolverCase.case_directory(CASES_DIR / "cavity", solver="icoFoam",
                                               edits=[{"file": "system/controlDict", "key": "endTime", "value": "0.1"}]))
        flow.run()
        flow.wait(timeout=600.0)
        print("openfoam", report.version, {k: v.shape for k, v in flow.results().fields.items()})
    else:
        print("openfoam blocked:", report.why())

    heat = get_solver("fenicsx", workdir=Path(workdir) / "fenics")
    report = heat.check_environment()
    if report.ok:
        heat.prepare(SolverCase.conduction())
        heat.run()
        heat.wait(timeout=600.0)
        print("fenicsx", report.version, heat.results().scalars)
    else:
        print("fenicsx blocked:", report.why())
```

**What to expect.** ``` calculix converged 2.23 calculix ['S', 'U', 'max_displacement'] solid-fem converged 1.0.2 pinneapple-solid-fem ['S', 'U', 'max_displacement'] {'calculix': 0.000190748, 'solid-fem': 0.000189928} 0.004321 ```

**Where it lives**

- `pinneapple_simulation/external_solvers/contract.py` — `SolverCase`, `ExternalSolver`, `Requirement`, `EnvironmentReport`, `SolverStatus`, `SolverResults`, `classify_run`.
- `pinneapple_simulation/external_solvers/backends.py` — the backend classes and `get_solver`.
- `pinneapple_simulation/external_solvers/openfoam/environment.py` — `find_bashrc`, `probe`.
- `pinneapple_simulation/external_solvers/calculix/runner.py` — `ccx_executable` (`PINNEAPPLE_CCX`, `PATH`, local prefixes).
- `pinneapple_simulation/external_solvers/fenics/remote.py` — runs the same `FEnicsBridge` in the interpreter that has `dolfinx`, JSON in and `.npz` out.
- `scripts/program/backend_runs.py` + `docs/program/backend_runs.json` — the three runs, recorded.
- Tests: `tests/test_solver_contract.py`, `tests/test_program_backend_runs.py`.

*Template: [07-openfoam-fenicsx-calculix-end-to-end.md](07-openfoam-fenicsx-calculix-end-to-end.md)*

## 08 · Numerical and algebraic methods

**What it answers.** Linear algebra and numerical families: LU, QR, Cholesky, CG, GMRES, BiCGSTAB, and what each requires.

Two layers, one namespace. **`pp.linalg`** gives the six linear-solver families — LU, QR, Cholesky, CG, GMRES, BiCGSTAB — as *the same objects* `pinneapple_analysis.numerics.linalg` already had (`pp.linalg.lu_factor is pinneapple_analysis.numerics.linalg.lu_factor`), beside the operator layer it already carried: `LinearOperator`, `arnoldi`, `pod`, `modal_analysis`, `condition_estimate`, `adjoint_sensitivity`. **`pp.solvers.families()`** is one table over FEM/FVM/FDM/BEM/SPH/LBM/spectral/meshless, ODE/DAE, eigenvalue and symbolic, each resolving to its entry point at call time and carrying the weakest catalogue status of the methods behind it.

```python
import numpy as np

import pinneapple as pp

spd = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
b = np.array([1.0, 2.0, 3.0])
exact = np.linalg.solve(spd, b)

print(np.round(pp.linalg.lu_solve(pp.linalg.lu_factor(spd), b) - exact, 12).tolist())
print(np.round(pp.linalg.cholesky_solve(pp.linalg.cholesky(spd), b) - exact, 12).tolist())
print(pp.linalg.conjugate_gradient(spd, b, tol=1e-12, max_iter=10).iterations,
      pp.linalg.bicgstab(spd, b, tol=1e-12).iterations,
      pp.linalg.gmres(spd, b, tol=1e-12)[1])
print(np.round(pp.linalg.gmres(spd, b, tol=1e-12)[0] - exact, 12).tolist())

tall = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
q, r = pp.linalg.householder_qr(tall)
print(np.allclose(q @ r, tall), np.allclose(q.T @ q, np.eye(3)))

for name, entry in pp.linalg.SOLVERS.items():
    print(f"{name:<9} {entry['requires']}")

try:
    pp.linalg.cholesky(np.array([[4.0, 1.0], [3.0, 2.0]]))
except ValueError as refusal:
    print("refused:", refusal)
```

```python
import pinneapple as pp

print(pp.solvers.summary())
for row in pp.solvers.table():
    print(f"{row['family']:<10} {row['kind']:<8} {row['status']:<15} {row['reachable']!s:<5} {row['entry']}")
print(pp.solvers.describe("lbm")["note"])
```

**What to expect.** ``` [0.0, 0.0, 0.0] [-0.0, 0.0, -0.0] 3 3 3 [0.0, -0.0, -0.0] True True lu        square, nonsingular; no symmetry needed qr        any shape; the least-squares answer for a tall matrix cholesky  symmetric positive definite -- refused otherwise, not silently patched cg        symmetric positive definite; converges in exact arithmetic in <= n steps gmres     square, nonsingular, any structure bicgstab  square, nonsingular; cheaper per iteration than GMRES but may break down refused: not symmetric: A[0, 1] = 1 but A[1, 0] = 3. Cholesky reads the lower triangle only, so a non-symmetric matrix would factor a different matrix; symmetrise it first (e.g. 0.5 * (A + A.T)) if that was the intent ```

**Where it lives**

- `pinneapple_analysis/linalg.py` — the namespace: `LinearOperator`, `arnoldi`, `pod`, `modal_analysis`, `condition_estimate`, `adjoint_sensitivity`, `SOLVERS`, and the six solver families bound from below.
- `pinneapple_analysis/numerics/linalg.py` — `lu_factor`/`lu_solve`, `householder_qr`, `cholesky`/`cholesky_solve`, `conjugate_gradient`, `gmres`, `bicgstab`, the stationary iterations, `lanczos`, the truncated SVD.
- `pinneapple_solvers/families.py` — `families`, `family`, `describe`, `table`, `summary`.
- `pinneapple_catalog/method_status.json` — the only authority allowed to call a method *validated*.
- Tests: `tests/test_linalg_solvers.py`, `tests/test_solver_families.py`.

*Template: [08-numerical-and-algebraic-methods.md](08-numerical-and-algebraic-methods.md)*

## 09 · Automatic solver selection

**What it answers.** Solver selection from the specification and from what this machine actually has.

`pinneapple_physics.solver_selection.select(spec)` answers one question with two possible endings and no third: **a choice with its reason**, or **a refusal with every reason**. It runs the consistency pass first, so a specification that cannot be solved never gets a confident recommendation; then it drops the families whose own citation refuses the *case* (not only the equation family); then it ranks what is left against two pieces of evidence — what is **measured** on this machine and what the catalogue will vouch for. `available()` is the probe behind the first.

```python
import pinneapple as pp
from pinneapple_physics.solver_selection import available, select

print(available())
choice = select(pp.get_preset("poisson_2d"))
print(choice.status, choice.chosen, choice.candidates, choice.evidence)
print(choice.rationale[:96])
for note in choice.notes:
    print("note:", note[:96])
```

```python
import dataclasses

import numpy as np

import pinneapple as pp
from pinneapple_physics.pde_environment.conditions import ConditionSpec
from pinneapple_physics.pde_environment.spec import PDETermSpec, ProblemSpec
from pinneapple_physics.solver_selection import select

# 1. a specification that contradicts itself: dim says 3, two spatial axes are declared
broken = ProblemSpec(name="broken", dim=3, coords=("x", "y"), fields=("u",),
                     pde=PDETermSpec(kind="poisson", fields=("u",), coords=("x", "y")),
                     conditions=(ConditionSpec(name="wall", kind="dirichlet", fields=("u",)),))
refusal = select(broken)
print(refusal.status, refusal.chosen, refusal.refusals[0])

# 2. compatibility before ranking: fdm3d documents "Dirichlet zero on all six faces" and refuses any other wall
spec = pp.get_preset("transient_heat_3d")
hot = dataclasses.replace(spec, conditions=tuple(
    dataclasses.replace(c, value_fn=lambda x, ctx, _v=300.0: np.full((x.shape[0], 1), _v))
    if c.name == "T_boundary" else c
    for c in spec.conditions))
cold_choice, hot_choice = select(spec), select(hot)
print(cold_choice.chosen, "->", hot_choice.chosen, hot_choice.candidates)
print(dict(hot_choice.excluded)["fdm3d"])
```

**What to expect.** ``` {'openfoam': True, 'calculix': True, 'su2': True, 'elmer': False, 'gmsh': True, 'dolfinx': False, 'fenics': True, 'pinn': True, 'numerical_solvers': True} ok fem ('fem', 'fdm', 'pinn') (('fem', 'validated'), ('fdm', 'validated')) spec.pde.kind='poisson' (dim=2) matches fem's documented scope (fem.py FEMSolver docstring: 'poi note: spectral (FFT-based) also covers periodic-BC Poisson problems but is never auto-recommended here note: recorded evidence — fem: validated (S2) note: absent on this machine: dolfinx, elmer ```

**Where it lives**

- `pinneapple_physics/solver_selection.py` — `select`, `available`, `Selection`, `Evidence`, `evidence_table`, `REQUIREMENTS`.
- `pinneapple_analysis/verification/solver_orchestration.py` — `select_solver_family` and the documented scope per family that the ranking reads (`_CLASSICAL_SOLVER_SCOPE`).
- `pinneapple_physics/pde_environment/consistency.py` — the pass that runs first.
- `pinneapple_physics/pde_environment/identifiability.py` — the second specification pass.
- `pinneapple_catalog/method_status.json` — the record behind `evidence_table()`.
- `pp.recommend()` and `pinneapple_advisor` — the higher-level doors onto the same choice.
- Tests: `tests/test_solver_selection.py` (31).

*Template: [09-automatic-solver-selection.md](09-automatic-solver-selection.md)*

## 10 · Unified Dataset API

**What it answers.** The physical dataset as a schema, with its seven gates and the formats this installation reads.

A physics dataset as **one schema**, and the gates that decide whether it can be used. `pp.dataset` is the door onto `pinneapple_data.schema` — a `PhysicsDataBundle` with a manifest (units, node/cell location, licence, the SHA-256 of every input) and the arrays it points at — plus `run_gates`, which is the seven gates the schema defines: `integrity`, `units`, `location`, `frame`, `provenance`, `conservation`, `reference`. The rule the gates keep is that a check which *cannot* be asked is `not run` and says so, rather than passing by default. Reach for this when you have arrays and a provenance story, and you need the two to be checkable before anyone trains on them.

```python
import numpy as np

import pinneapple as pp

x = np.linspace(0.0, 1.0, 8)
y = np.linspace(0.0, 1.0, 8)
temperature = 300.0 + 100.0 * np.meshgrid(x, y, indexing="ij")[0]


def bundle(**provenance):
    return pp.dataset.PhysicsDataBundle.from_arrays(
        {"axis:x": x, "axis:y": y, "field:T": temperature},
        axes=[pp.dataset.AxisSpec(name="x", unit="m"), pp.dataset.AxisSpec(name="y", unit="m")],
        fields=[pp.dataset.Field.from_array("T", temperature, unit="K", axes=["x", "y"])],
        source="bar, steady temperature", **provenance)


report = pp.dataset.run_gates(bundle(license="CC-BY-4.0", kind="simulation"))
print(bundle(license="CC-BY-4.0", kind="simulation").manifest.id, report.ok, report.failed)
print([result.check_id for result in report.results])
for result in report.results:
    if result.passed is None:                 # not run: the gate says why, and does not count as a pass
        print(f"{result.check_id:<12} {result.passed!s:<5} {result.detail.split(' (')[0]}")

unsigned = pp.dataset.run_gates(bundle())
print(unsigned.ok, unsigned.failed)
print(unsigned.get("provenance").detail.split(" (")[0][:104])
```

```python
import numpy as np

import pinneapple as pp

found = pp.dataset.formats()
print(sum(info["available"] for info in found.values()), "of", len(found), "readable",
      sorted(name for name, info in found.items() if not info["available"]))
print({name: info["reader"] for name, info in found.items() if info["reader"] not in ("core", "pinneapple")})

plate_a = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
plate_b = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
a = pp.dataset.GeometryIdentity.from_points(plate_a, name="plate_a")
b = pp.dataset.GeometryIdentity.from_points(plate_b, name="plate_b")
data = pp.dataset.VariableMeshDataset((a, a, b))
print(data.geometry_ids(), data.groups(), data.check())

leaking = pp.dataset.VariableMeshDataset((a, pp.dataset.GeometryIdentity.from_points(plate_b, name="plate_a")))
print(leaking.check())
```

**What to expect.** ``` bar-steady-temperature True [] ['integrity', 'units', 'location', 'frame', 'provenance', 'conservation', 'reference'] conservation None  no conserved field was named for this bundle reference    None  no reference array was given False ['provenance'] licence is 'unknown': the data cannot be redistributed until it is known; no citation and no url: an ext ```

**Where it lives**

- `pinneapple/dataset.py` — the namespace and `formats()` (measured with `importlib`, eleven named formats).
- `pinneapple_data/schema/bundle.py` — `PhysicsDataBundle`, `from_arrays`, `digest`, `verify`.
- `pinneapple_data/schema/gates.py` — `GATES`, `run_gates`, `GateReport`, `GateResult`, `GateNotApplicable`.
- `pinneapple_data/schema/models.py` — `Field`, `AxisSpec`, `ArrayRef`, `Provenance`, `Verification`.
- `pinneapple_data/geometry_identity.py` — `GeometryIdentity`, `VariableMeshDataset`, `KINDS`.
- `pinneapple_data/leakage` — the split the geometry ids feed.
- Tests: `tests/test_dataset_namespace.py`, `tests/test_geometry_identity.py`.

*Template: [10-unified-dataset-api.md](10-unified-dataset-api.md)*

## 11 · Parametric simulation factory

**What it answers.** The parametric factory: DOE to solver to study dataset, with a measured budget.

One campaign, five steps, in one call: **CAD → DOE → solver → dataset → quality control**. `run_factory` lives in `pinneapple_autolab.factory` and takes a `DesignStudy` (the same spec `run_study` uses), a `Simulator`, and a folder to write to. It evaluates the reference design first, then the designs the DOE planned, on a **thread** pool (`workers=N`) — a solver is a subprocess or a caller's function and neither survives being pickled into a process pool. The rows keep the order the DOE planned them in whatever order they finish, a failing case is a rejected row with its reason, and every row carries its own provenance.

```python
import tempfile
from pathlib import Path

from pinneapple_analysis.design_study import Base, Budget, DesignStudy, Evaluator, Objective, Quantity, Variable
from pinneapple_autolab import FunctionSimulator
from pinneapple_autolab.factory import MaximinDoe, TemplateGeometry, run_factory

spec = DesignStudy(
    kind="surrogate", title="bend",
    base=Base(kind="geometry", ref="pp.geometries:pipe_bend_90",
              variables=[Variable("diameter", 0.05, 0.2, unit="m"),
                         Variable("bend_ratio", 1.0, 3.0, unit="R/D")],
              baseline={"diameter": 0.0762, "bend_ratio": 1.5}),
    evaluator=Evaluator(tool="toy.bend", inputs={"diameter": "diameter", "bend_ratio": "bend_ratio"},
                        outputs=[Quantity("dp", "Pa"), Quantity("er", "mm/year")],
                        conditions={"speed_m_s": 20.0}),
    objectives=[Objective("dp", "min")],
    budget=Budget(max_evaluations=7, n_doe=6, n_verify=0, seed=0))


def model(design):
    """A model, not a solver: both outputs are toy functions and are declared as such."""
    return {"dp": 900.0 * float(design["bend_ratio"]) / float(design["diameter"]),
            "er": 0.1 * float(design["bend_ratio"])}


def diverges(design):
    return "diverged" if float(design["bend_ratio"]) > 2.5 else None


run = run_factory(spec, FunctionSimulator(model, ["dp", "er"], fail=diverges),
                  out=str(Path(tempfile.mkdtemp()) / "run"), workers=4, doe=MaximinDoe(),
                  geometry=TemplateGeometry("pipe_bend_90", build=False))

print(run.status, run.decision, len(run.rows), len(run.accepted), run.dataset["n_rows"])
print(run.budget["planned"], run.budget["spent"]["accepted"], run.budget["spent"]["rejected"],
      run.budget["spent"]["workers"])
print([row.purpose for row in run.rows], run.rows[0].params)
print(run.rejected[0].reasons)
```

```python
import tempfile
from pathlib import Path

from pinneapple_analysis.design_study import Budget, DesignStudy
from pinneapple_autolab import FunctionSimulator
from pinneapple_autolab.factory import GivenDesigns, TemplateGeometry, run_factory

spec = DesignStudy(
    kind="surrogate", title="bend, fixed designs",
    base={"kind": "geometry", "ref": "pp.geometries:pipe_bend_90",
          "variables": [{"name": "diameter", "lower": 0.05, "upper": 0.2, "unit": "m"},
                        {"name": "bend_ratio", "lower": 1.0, "upper": 3.0, "unit": "R/D"}],
          "baseline": {"diameter": 0.0762, "bend_ratio": 1.5}},
    evaluator={"tool": "toy.bend", "inputs": {"diameter": "diameter", "bend_ratio": "bend_ratio"},
               "outputs": [{"name": "dp", "unit": "Pa"}], "conditions": {"speed_m_s": 20.0}},
    objectives=[{"output": "dp", "sense": "min"}],
    budget=Budget(max_evaluations=4, n_doe=2, n_verify=0, seed=0))

run = run_factory(spec, FunctionSimulator(lambda design: {"dp": 900.0 / float(design["diameter"])}, ["dp"]),
                  out=str(Path(tempfile.mkdtemp()) / "run"), workers=2,
                  doe=GivenDesigns([{"diameter": 0.1, "bend_ratio": 2.0}]),
                  geometry=TemplateGeometry("pipe_bend_90", build=False))
print(len(run.rows), run.dataset["n_rows"], [row.purpose for row in run.rows])
print([round(row.params["diameter"], 4) for row in run.rows], [round(row.outputs["dp"], 3) for row in run.accepted])
print(run.budget["planned"]["doe"], run.budget["spent"]["wall_s"] > 0.0, run.status, run.decision)
```

**What to expect.** ``` inconclusive REVIEW 7 5 5 {'doe': 6, 'max_evaluations': 7, 'cases': 7} 5 2 4 ['baseline', 'doe', 'doe', 'doe', 'doe', 'doe', 'doe'] {'diameter': 0.0762, 'bend_ratio': 1.5} ['simulation ran: diverged', 'outputs complete: missing dp, er; '] ```

**Where it lives**

- `pinneapple_autolab/factory/factory.py` — `run_factory`, `FactoryRun`, `FactoryRow`, `Status`, `default_geometry`, `_budget`.
- `pinneapple_autolab/factory/interfaces.py` — `Geometry`, `TemplateGeometry`, `AsIsGeometry`, `Doe`, `MaximinDoe`, `GivenDesigns`, `DatasetWriter`, `StudyDatasetWriter`.
- `pinneapple_autolab/factory/qc.py` — `FactoryQc`, `row_verdict`, `KEPT`/`REJECTED`.
- `pinneapple_analysis/design_study` — `DesignStudy`, `Base`, `Budget`, `Evaluator`, `Objective`, `Quantity`, `Variable`, `Budget.planned`.
- `pinneapple_design/fitmesh` — the templates (`TEMPLATES`, `pipe_bend_90`) and the CAD arrow (`cad.build_variant`).
- Tests: `tests/test_autolab_factory.py` (34).

*Template: [11-parametric-simulation-factory.md](11-parametric-simulation-factory.md)*

## 12 · Unified Surrogate API

**What it answers.** One doorway to 107 architectures: build, train, predict, evaluate, save, load, export.

One door onto every registered architecture — 108 of them once `pinneapple` has been imported, 107 in the neural registry alone, because `ts_fno` is registered by a module the facade pulls in: **build, train, predict, evaluate, save, load, export**. Before any of them comes the question that must be settled first — *can this model take my data?* — and the answer is a refusal with the reason rather than a reshape that would answer a different question. Use this when you have data and want a surrogate, and you do not want to learn each family's own convention to get one.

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

```python
import pinneapple as pp

data = pp.surrogate.representation("2d", "structured_grid", ("u", "v"))
ok, reason = pp.surrogate.compatible("mesh_graph_net", data)
print(ok, reason)
print("alternatives:", pp.surrogate.alternatives(data)[:5])
```

```python
import pinneapple as pp

audit = pp.surrogate.audit()
print(audit["reachable"], "of", audit["registered"], "build and answer")
for category, names in audit["by_category"].items():
    print(category, len(names), "—", audit["categories"][category])

from pinneapple_neural.surrogate_interface import probe_verbs, verbs_audit

print(probe_verbs("dmd")["verbs"])     # a projection: fitted, not descended
print(verbs_audit()["reached"])        # every verb, counted over the whole registry
```

**What to expect.** The six verbs against one object. `train` returns one mean loss per epoch; `predict` accepts the library's batch dict (or positional tensors for a family that declares them by name); `save`/`load` round-trip the weights *and* the representation, so a model can be checked against the data it will be asked about; `export` writes a TorchScript file — and refuses, with the contract that refuses it, when the representation is not a tensor (a sequence, a graph, a function space).

**Where it lives**

- `pinneapple_neural/surrogate_interface.py` — `Representation`, `compatible`/`alternatives`, `Surrogate`, `audit`, `probe`, `probe_verbs`, `verbs_audit`, `canonical`.
- `pinneapple/surrogate.py` — the namespace, plus `fit`, `screen`, `uncertainty`, `pipeline` for the longer workflows.
- `pinneapple_neural/architectures/base.py` — `as_tensor`, `restore_state`, `recover_fitted_state`: what a prediction is and what a checkpoint has to carry for a fitted estimator to be reloadable.
- Tests: `tests/test_surrogate_interface.py` (38), `tests/test_loss_accounting.py`.

*Template: [12-unified-surrogate-api.md](12-unified-surrogate-api.md)*

## 13 · Architecture capability registry

**What it answers.** The capability registry: what each architecture accepts, measured rather than declared.

The registry holds every architecture this library can build and records, per model, its family, its `input_kind`, what it expects and what it predicts. It did not answer the question a user asks first — *can this model take my problem?* — because that question decomposes into two the `input_kind` string only encodes. `pp.models` is the door onto `pinneapple_neural.architectures.capabilities`, which derives the dimensionality and the geometry from an explicit table, and onto `pinneapple_neural.architectures.costs`, which measures what each one costs. Reach for it before building anything: a filtered search that never relaxes a constraint is cheaper than training the wrong family and reading the loss.

```python
import pinneapple as pp
from pinneapple_neural.architectures.capabilities import unclassified

caps = pp.models.capabilities()
print(len(caps), "architectures,", len({c.family for c in caps.values()}), "families")
print("fno:", caps["fno"].dimensions, "|", caps["fno"].geometry, "|", caps["fno"].physics_loss)
print("unclassified input kinds:", unclassified())

print(pp.models.find(dimensions="3d", geometry="structured_grid"), "take a 3-D grid")
print(pp.models.explain(geometry="mesh_graph", physics_loss=True))
print(pp.models.explain(family="does_not_exist"))
```

```python
import pinneapple as pp

for name in ("vanilla_pinn", "fno2d", "equivariant_gnn"):
    cost = pp.models.cost(name)
    if cost["measured"]:
        print(f"{name:<15} {cost['parameters']:>8} parameters {cost['bytes_training'] / 1e6:>8.2f} MB training "
              f"build {cost['seconds_build'] * 1e3:>6.2f} ms forward {cost['seconds_forward'] * 1e6:>7.1f} us")
    else:
        print(f"{name:<15} not measured: {cost['reason']}")
```

**What to expect.** `108 architectures, 16 families`, then `fno: 1d | structured_grid | False` — the FNO is a grid model and does not carry a physics loss — then `unclassified input kinds: []`, which is the ratchet: a new `input_kind` that the table does not classify fails the suite instead of dropping out of every search. Then five 3-D grid models, then `1 architecture(s) satisfy geometry='mesh_graph', physics_loss=True: physics_mgn.`, then the sentence naming the constraint that emptied the set: `No registered architecture has family='does_not_exist'; the request cannot be met by relaxing the other constraints.` A constraint is never widened, and `explain` says which one emptied the result instead of returning a shorter list.

**Where it lives**

- `pinneapple_neural/architectures/capabilities.py` — `_INPUT_KINDS`, `Capability`, `capabilities()`, `find()`, `explain()`, `table()`, `unclassified()`.
- `pinneapple_neural/architectures/costs.py` — `measure()`, `table()`, `summary()`; the measurement reuses the same instance `pinneapple_neural.surrogate_interface.probe` builds, so the two tables cannot measure different models.
- `pinneapple_models/__init__.py` — the `pp.models` shim (`capabilities`, `find`, `explain`, `cost`, `costs`, `cost_summary`).
- Refusal at build time: `pinneapple_neural/surrogate_interface.py::Surrogate.build` raises `IncompatibleRepresentation` rather than reshaping the input.
- Tests: `tests/test_model_capabilities.py`, `tests/test_architecture_costs.py`.

*Template: [13-architecture-capability-registry.md](13-architecture-capability-registry.md)*

## 14 · Multi-architecture benchmark

**What it answers.** Comparing architectures with seeds and verification gates.

`pinneapple_arena.fieldbench` runs one experiment: several architectures, the same data, the same wall-clock budget, several seeds, and one leaderboard on disk. The benchmark's own `protocol.run_benchmark` scores one table for one seed; a study someone can defend needs repeats, a budget, and a record. `pinneapple_arena.fieldbench.memory` closes the other half of the question — parameters, training footprint and the measured resident-set change per trial — so the ranking is accuracy *beside* cost, not accuracy alone. Reach for this when you have to choose between families on your own data rather than on a paper's.

```python
import json
import tempfile
from pathlib import Path

import numpy as np

from pinneapple_arena.fieldbench import ExperimentSettings, OpenDatasetSpec, run_experiment

root = Path(tempfile.mkdtemp())
(root / "cases").mkdir()
rng = np.random.default_rng(0)
entries = []
for i in range(6):
    xy = rng.uniform(0, 1, (24, 2))
    q = 0.005 + 0.004 * (i % 3)
    np.savez(root / "cases" / f"c{i}.npz", xy=xy,
             p=(q * 1e4) * np.exp(-((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)),
             u=np.sin(xy[:, 0]) * q, v=np.cos(xy[:, 1]) * q)
    entries.append({"id": f"c{i}", "geometry_id": f"g{i % 3}", "path": f"cases/c{i}.npz",
                    "design": {"flow_rate_m3s": q, "rpm": 1450.0 + 800 * (i // 3)}})
(root / "dataset.json").write_text(json.dumps({
    "schema": "pinneapple-open-dataset-v1", "name": "pump-toy", "format": "npz", "coordinates": "xy",
    "fields": {"pressure": "p", "velocity_x": "u", "velocity_y": "v"},
    "design": ["flow_rate_m3s", "rpm"],
    "units": {"coordinates": "m", "pressure": "Pa", "velocity_x": "m/s", "velocity_y": "m/s"},
    "cases": entries, "splits": {"fractions": [0.34, 0.33, 0.33], "by": "geometry", "seed": 0}}))

spec = OpenDatasetSpec.load(root / "dataset.json")
result = run_experiment(spec, architectures=["transolver_lite", "pointnet"],
                        settings=ExperimentSettings(epochs=1, seeds=(0,), n_boot=20, patience=5),
                        out_dir=root / "run")
print(result["table"])
for row in result["rows"]:
    print(f"{row['architecture']:<16} Rel L2 {row['rel_l2_mean']:.4f}  latency {row['latency_ms']:.2f} ms  "
          f"training footprint {row['bytes_training'] / 1e6:.2f} MB  spread {row['pred_spread']:.2g}")
print(sorted(Path(path).name for path in result["paths"].values()))
```

**What to expect.** A markdown leaderboard with `Rel L2`, `R²`, `spread`, `params (M)`, `train (s)`, `latency (ms)` and `memory (MB)` in one row per architecture, then the same two rows as one line each: with one epoch and one seed `transolver_lite` sits at Rel L2 0.4547 with a 2.44 MB training footprint and `pointnet` at 0.4677 with 3.46 MB; the per-trial latencies are single-digit milliseconds and move between runs, so they are read as an order of magnitude, not as a score. The `⚠` marks are the point: both `spread` values are far below 0.05, so both models are predicting the mean and the Rel L2 is a statement about the data, not a usable model. `sorted(...)` prints `['config.json', 'leaderboard.md', 'metrics.json', 'report.md']` — the settings and the dataset manifest, every trial seed by seed, the aggregated table, and the table with a paragraph per row. The `ExperimentalWarning` on import is expected.

**Where it lives**

- `pinneapple_arena/fieldbench/experiment.py` — `ExperimentSettings`, `run_experiment`, `aggregate`, `_table`, `_prediction_spread`.
- `pinneapple_arena/fieldbench/memory.py` — `footprint`, `Trial`, `rss_bytes`, `peak_rss_bytes`; the resident-set delta is a lower bound on the peak and is named `rss_delta` for that reason.
- `pinneapple_arena/fieldbench/protocol.py` — `run_benchmark`, `FieldDataset`, `subsample_nodes`.
- `pinneapple_arena/fieldbench/library.py` — `resolve`, `catalog_architectures`; a row that cannot be built is recorded as unavailable with its reason and does not take the table down.
- Tests: `tests/test_fieldbench_experiment.py`, `tests/test_fieldbench_memory.py`.

*Template: [14-multi-architecture-benchmark.md](14-multi-architecture-benchmark.md)*

## 15 · AutoSurrogate and HPO

**What it answers.** Automatic search over architecture and hyperparameters inside a declared budget.

`pinneapple_neural.auto_surrogate` chooses a surrogate for you: it screens the registry by what the data is, searches a small explicit grid on the **validation** set within a trial and time budget, and reports the best point it visited. Three things make that honest, and the module does all three or it does not run: the filter runs before any trial and records why each candidate was removed; `search` has no test-set parameter at all, so it cannot tune against the set the result is quoted on; and the winner is called *best observed*, never optimal. Reach for it when you have data and no strong prior about which family should fit it.

```python
import torch

from pinneapple_neural.auto_surrogate import Budget, screen, search
from pinneapple_neural.surrogate_interface import Representation

rep = Representation("2d", "structured_grid", ("u", "v"))
generator = torch.Generator().manual_seed(0)
train = [{"x": torch.randn(2, 2, 8, 8, generator=generator), "y": torch.randn(2, 1, 8, 8, generator=generator)}]
validate = [{"x": torch.randn(2, 2, 8, 8, generator=generator),
             "y": torch.randn(2, 1, 8, 8, generator=generator)}]

kept, rejected = screen(rep, ["fno2d", "unet", "vanilla_pinn", "mesh_graph_net"])
print("kept:", kept)
print("rejected:", {name: reason[:40] for name, reason in rejected.items()})

result = search(rep, train, validate, architectures=["fno2d", "conv2d", "mesh_graph_net"],
                budget=Budget(max_trials=4, epochs_per_trial=1, max_seconds=20))
print(result.claim)
for trial in result.trials:
    print(" ", trial.describe())
print("screened out before the search:", list(result.screened_out))
```

**What to expect.** `kept: ['fno2d', 'unet']`, and the two rejected architectures carrying the reason the capability table gives — `vanilla_pinn takes point_cloud, not structured_grid`, `mesh_graph_net takes mesh_graph, not structured_grid`. Then the claim, which never says optimal: `best observed within the budget: fno2d at validation 1.0467, from 4 trial(s) in 0.7s, stopped by trials. This is the best point visited, not a global optimum: the space was not searched exhaustively.` (the 0.7 s is wall clock and moves between runs). Below it, one line per trial with its settings, its validation loss and its own runtime — for a synthetic random target the losses sit near 1.0 and differ in the third decimal, which is the honest size of the signal. `stopped_by` is `trials` when the trial count binds and `seconds` when the clock does; whichever binds is named.

**Where it lives**

- `pinneapple_neural/auto_surrogate.py` — `Budget`, `Trial`, `Result` (with `claim` and `describe`), `SPACE`, `screen`, `search`, `_input_kind`.
- The space is a size grid per `input_kind`, and the required constructor arguments come from `pinneapple_neural.surrogate_interface.synthetic`, so a search cannot drift from what the probe measured.
- Underlying HPO: `pinneapple_tools.hpo_experiments`, `scripts/benchmark_bayesopt.py`, `pinneapple_autolab.study.benchmark.Board.select`.
- Tests: `tests/test_auto_surrogate.py` — including `::test_the_search_has_no_parameter_for_a_test_set` and `::test_the_claim_never_says_optimal`.

*Template: [15-autosurrogate-and-hpo.md](15-autosurrogate-and-hpo.md)*

## 16 · Loss factory

**What it answers.** The loss factory: PDE, boundary, energy and symmetry terms, and the balancer.

A physics loss is several terms with weights, and the two halves of that sentence lived in different packages: `pinneapple_core.loss` holds the terms (`pde`, `boundary`, `initial`, `interface`, `conservation`, `energy`, `symmetry`, `supervised`, `inverse`, `combine`) with a `Balancer` protocol, and `pinneapple_neural.trainer` holds the seven weighting schemes. `pp.losses` is the door onto both — it re-exports the same objects rather than reimplementing them — and adds the piece neither had: `LossTracker`, which records per term and per step the value, the weight in force and the *measured* norm of the gradient that term contributed. Reach for it when a run stalls and you need to know which term stopped training, and when a combined loss of one number is not enough to answer that.

```python
import torch
import pinneapple as pp

print("balancers:", sorted(pp.losses.balancers()))

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
tracker = pp.losses.LossTracker(parameters=list(model.parameters()))

for _ in range(4):
    optimiser.zero_grad()
    x = torch.randn(64, 2, requires_grad=True)
    z = model(x)
    dz = torch.autograd.grad(z.sum(), x, create_graph=True)[0]
    terms = {"pde": pp.losses.pde(dz),                 # mean squared residual
             "bc": pp.losses.boundary(z[:8], 0.0),     # value on the boundary
             "ic": pp.losses.initial(z[8:16], 1.0)}    # initial condition, a term of its own
    weights = {"pde": 1.0, "bc": 10.0, "ic": 10.0}
    tracker.record(terms, weights=weights)             # before the step, while the graph still exists
    pp.losses.combine(terms, weights=weights).backward()
    optimiser.step()

summary = tracker.summary()
print(summary["steps"], "steps, dominant term:", tracker.dominant(), "total", round(summary["total"], 4))
for name, info in summary["terms"].items():
    print(f"  {name:<4} value {info['value']:.6f}  weight {info['weight']}  drift {info['weight_drift']:+.3f}  "
          f"gradient norm {info['gradient_norm']:.4f}  negligible {info['negligible']}")
```

```python
import torch
import pinneapple as pp

pred = torch.tensor([1.0, 2.0])
terms = {"bc": pp.losses.boundary(pred, 0.0), "ic": pp.losses.initial(pred, 0.0)}
fixed = pp.losses.Balancer(strategy="fixed", names=["bc", "ic"], weights={"bc": 1.0, "ic": 10.0})
print(float(terms["bc"]), float(terms["ic"]), float(fixed(terms)), fixed.weights)

try:
    pp.losses.interface(torch.zeros(3), torch.ones(3), kind="flux")
except ValueError as refusal:
    print("refused:", str(refusal)[:90])

try:
    pp.losses.initial(pred, 0.0, order=1)
except ValueError as refusal:
    print("refused:", str(refusal)[:60])
```

**What to expect.** `balancers: ['automatic', 'gradnorm', 'loss_ratio', 'ntk', 'relobralo', 'self_adaptive', 'softadapt']`, then `4 steps, dominant term: ic total 12.5924`, then one line per term. The numbers move with the seed; the shape does not: `ic` carries the loss at a gradient norm near 3.3, `bc` at 0.47, `pde` at 0.09, and every `negligible` is `False`. `record` has to run **before** `backward()` — the gradient norm is read out of the autograd graph, and after the step there is no graph left to read, so `gradient_norm` comes back `None` rather than `0.0`.

**Where it lives**

- `pinneapple/losses.py` — the namespace: the terms, `LossTracker`, `TermRecord`, `balancers()`, `balancer(name)`.
- `pinneapple_core/loss.py` — the terms themselves, `Balancer`, `list_strategies`; `initial` and `interface` are first-class terms, not boundary cases with a different name.
- `pinneapple_core/loss_tracking.py` — `LossTracker.record`/`summary`/`dominant`/`history`, `TermRecord`, `NEGLIGIBLE_FRACTION`.
- `pinneapple_neural/trainer/` — the seven weighting schemes; `Trainer(track_terms=True)` snapshots the same record once per epoch.
- Tests: `tests/test_losses.py`, `tests/test_loss_accounting.py`.

*Template: [16-loss-factory.md](16-loss-factory.md)*

## 17 · Data splitting and generalization

**What it answers.** Data splits without leakage: by parameter, by time, by fidelity, and the operating domain.

A split decides what a score means, and the usual failure is not the ratio but the key: a random split of samples that share a geometry, a run or a parameter neighbourhood measures memorisation and reports it as generalization. `pinneapple_data.leakage` is the audit for that — `split` by a named key, `audit`/`audit_all` for the values present on both sides, plus the splits a single hold-out cannot express (`parameter_split`, `temporal_split`, `fidelity_split`) and a normaliser fitted on the training rows only. `pinneapple_data.split_artifact` answers the other half: how far the held-out part sits outside the training range, per feature, so a held-out score is read as an answer about a regime only when it is one. Reach for this before quoting any held-out number.

```python
from pinneapple_data.leakage import audit_all, parameter_split, split

rows = [{"id": f"r{i}", "geometry_id": f"g{i % 4}", "re": 1e4 * (1 + i // 4), "cd": 0.1 + 0.01 * i}
        for i in range(24)]

train, test = split(rows, by="geometry_id", fraction=0.25, seed=0)
print(len(train), len(test), audit_all(train, test))

random_train, random_test = split(rows, by="id", fraction=0.25, seed=0)
print("a random split leaks:", audit_all(random_train, random_test))

band_train, band_test = parameter_split(rows, by="re", hold_out=(5e4, 6e4))
print("band held out:", len(band_train), len(band_test), sorted({row["re"] for row in band_test}))
```

```python
import numpy as np

from pinneapple_data.split_artifact import SplitArtifact, operating_domain

# 40 rows on a Reynolds sweep; the last eight are held out as a regime, not sampled at random
re = np.linspace(1e4, 5e4, 40)
aoa = np.concatenate([np.linspace(-4.0, 12.0, 32), np.linspace(0.0, 8.0, 8)])
artifact = SplitArtifact(indices={"train": np.arange(0, 32), "val": np.arange(0, 0), "test": np.arange(32, 40)},
                         method="extrapolation", seed=0, n=40)
report = operating_domain(artifact, {"re": re, "aoa": aoa}, part="test")
print(report.describe())
print(report.in_domain, report.outside, report.worst())
```

**What to expect.** `18 6 {}` — a geometry split leaves no geometry on both sides. Then the same data split randomly: `a random split leaks: {'geometry_id': ['g0', 'g1', 'g2', 'g3']}`, which is the finding, not an error. Then `band held out: 16 8 [50000.0, 60000.0]`: the inclusive band `[5e4, 6e4]` is the test set and everything else trains, so the question becomes what happens *inside* an interval the model never saw. `split(rows, by=None)` raises rather than falling back to random; `fidelity_split` orders levels by `FIDELITY_LADDER`, so `fine` is not sorted before `medium`; `temporal_split` refuses rows that are not in time order and drops the boundary row between the last training window and the first test window.

**Where it lives**

- `pinneapple_data/leakage.py` — `split`, `audit`, `audit_all`, `fit_normalizer`, `apply_normalizer`, `group_kfold`, `leave_one_group_out`, `fidelity_split`, `parameter_split`, `temporal_split`, `FIDELITY_LADDER`, `KEYS`.
- `pinneapple_data/splits.py` — `SplitSpec`, `split_indices`: the notion of a fraction, shared with the artifact.
- `pinneapple_data/split_artifact.py` — `SplitArtifact` (`make`, `by_regime`, `check`, `fit_normalization`, `group_overlap`), `operating_domain`, `DomainReport`, `check_no_leakage`.
- Tests: `tests/test_splits.py` (including `::test_the_normaliser_is_fitted_on_the_training_rows_only`, `::test_a_random_split_is_refused_rather_than_assumed`), `tests/test_split_kinds_and_leakage.py`.

*Template: [17-data-splitting-and-generalization.md](17-data-splitting-and-generalization.md)*

## 18 · VeriPhysics end to end

**What it answers.** VeriPhysics: numerical verification, model validation and application acceptance, stage by stage.

VeriPhysics answers one question — may this result be used? — and phase 18 made the answer reachable per pipeline stage and separable into its three arguments. `pinneapple_veriphysics.stage_gates` is the inventory: eleven stages, each naming the callable that gates it, resolved by a test so the table cannot drift, plus the mapping from the program's five words onto the four verdicts the library actually uses. `pinneapple_veriphysics.stages` splits the verdict into *is the numerics right*, *does it match reality* and *may it be used for this*, as three entry points whose evidence cannot be substituted one for another. Reach for it before a result leaves your machine.

```python
from pinneapple_veriphysics.stage_gates import PROGRAM_VOCABULARY, coverage, ungated

print(len(coverage()), "stages, ungated:", ungated())
for row in coverage():
    print(f"  {row['stage']:<13} {row['gate']}")
print("ERROR ->", PROGRAM_VOCABULARY["ERROR"])
print("NOT RUN ->", PROGRAM_VOCABULARY["NOT RUN"])
```

```python
from pinneapple_veriphysics.metrology import Calibration, Instrument, Measurement, Repeatability
from pinneapple_veriphysics.stages import (
    application_acceptance, model_validation, numerical_verification,
)

calibration = Calibration(points=[(0.0, 0.0), (100.0, 100.0)], t=0.0, reference="dead weight", certificate="C-1")
gauge = Instrument(name="gauge", model="G", serial="SN-001", range=(0.0, 100.0), unit="kPa",
                   resolution=0.01, calibration=calibration)
measured = [Measurement(value=v, instrument=gauge, repeatability=Repeatability(n=10, std=0.05), t=0.0)
            for v in (10.0, 20.0, 30.0)]

verification = numerical_verification(steps=[0.2, 0.1, 0.05], errors=[4.1e-3, 1.02e-3, 2.6e-4], expected_order=2)
validation = model_validation(predicted=[10.02, 19.98, 30.01], measurements=measured, acceptance=2.0)
acceptance = application_acceptance(verification=verification, validation=validation, use="pressure-drop sizing")
for verdict in (verification, validation, acceptance):
    print(verdict.describe())

try:
    application_acceptance(verification=0.01, validation=validation, use="sizing")
except TypeError as refusal:
    print("refused:", str(refusal)[:80])
```

**What to expect.** `11 stages, ungated: []` — geometry, mesh, problem, solver, dataset, surrogate, inverse, uncertainty, multiphysics, twin and deployment each resolve to a real callable, e.g. `dataset pinneapple_data.schema:run_gates`. `ERROR -> None` is deliberate: a check that raised is recorded as `passed=None` too, so the word has no state of its own — giving it one would let a caller treat a crash as a fourth kind of evidence. `NOT RUN -> unvalidated (a critical check has passed=None)` says where the word lands and why: a mandatory check that did not run keeps the case unvalidated and the reason names the check.

**Where it lives**

- `pinneapple_veriphysics/stage_gates.py` — `STAGES`, `StageGate`, `resolve`, `coverage`, `ungated`, `VERDICTS`, `PROGRAM_VOCABULARY`.
- `pinneapple_veriphysics/stages.py` — `StageVerdict`, `STAGE_NAMES`, `numerical_verification`, `model_validation`, `application_acceptance`, `chain`.
- `pinneapple_veriphysics/validation_case.py` — `decide`, the four verdicts with their precedence.
- The gates the table resolves come from `pinneapple_data/schema.py`, `pinneapple_veriphysics/surrogate_gates.py`, `uncertainty_gate.py`, `mesh_views.py`, `pinneapple_analysis/inverse_problems/contracts.py`, `pinneapple_simulation/multiphysics/components.py`, `pinneapple_systems/digital_twin/api.py`.
- Tests: `tests/test_stage_gates.py`, `tests/test_veriphysics_stages.py`, `tests/test_stage_gates_end_to_end.py` (one real case per stage, and a test that fails when a stage has none).

*Template: [18-veriphysics-end-to-end.md](18-veriphysics-end-to-end.md)*

## 19 · Universal external model adapter

**What it answers.** A universal adapter for an external model, and the interface it has to meet.

A model does not have to be trained with PINNeAPPle to be verified with it. `pinneapple_veriphysics.model_adapter` defines one `PhysicsModel` contract — `predict`, an optional `jacobian`, an optional `step`, and declared units — and seven constructors that fill it: `from_callable`, `from_torch`, `from_sklearn`, `from_xgboost`, `from_keras`, `from_jax`, `from_onnx` (plus `from_onnx_file` for the safe path). `check_model` then tests the claims the adapter makes and records `NOT RUN` for the ones the model cannot honestly answer — an unsupported check is never a `PASS`. Reach for it when the model came from somewhere else and you still need to say what it does and does not do.

```python
import numpy as np
import torch

from pinneapple_veriphysics.model_adapter import check_model, from_callable, from_torch

probes = np.array([[1.0, 2.0], [3.0, 4.0], [0.5, -1.0]])

def linear(x):
    return np.column_stack([x[:, 0] + 2.0 * x[:, 1]])

black_box = from_callable(linear, input_names=["u", "v"], output_names=["q"],
                          units={"u": "m/s", "v": "m/s", "q": "m^2/s"})
report = check_model(black_box, probes)
print(black_box.contract.framework, "|", black_box.contract.gradient_source, "|", report.status)
for check in report.results:
    print(f"  {check.status:<8} {check.name} — {check.message}")

module = torch.nn.Linear(2, 1, bias=False)
with torch.no_grad():
    module.weight.copy_(torch.tensor([[1.0, 2.0]]))
analytic = from_torch(module, input_names=["u", "v"], output_names=["q"])
print(analytic.contract.gradient_source, "|", check_model(analytic, probes).status)
print(black_box.jacobian(probes).reshape(3, 1, 2)[:, :, :].tolist())
```

```python
import pickle
import tempfile
from pathlib import Path

import torch

from pinneapple_veriphysics.model_adapter import UnsafeArtifact, require_safe_artifact

folder = Path(tempfile.mkdtemp())

torch.save(torch.nn.Linear(2, 1).state_dict(), folder / "weights.pt")
print(require_safe_artifact(folder / "weights.pt"))

class Payload:
    def __reduce__(self):
        return (print, ("code ran on load",))

(folder / "hostile.pt").write_bytes(pickle.dumps(Payload()))
try:
    require_safe_artifact(folder / "hostile.pt")
except UnsafeArtifact as refusal:
    print("refused:", str(refusal)[:75])

(folder / "model.pkl").write_bytes(b"x")
try:
    require_safe_artifact(folder / "model.pkl")
except UnsafeArtifact as refusal:
    print("refused:", str(refusal)[:75])
```

```python
import torch

from pinneapple_veriphysics.external_model import Field, ModelSchema, verify_external_model

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
schema = ModelSchema(
    inputs=(Field("u", bounds=(-1.0, 1.0)), Field("v", bounds=(-1.0, 1.0))),
    outputs=(Field("q", unit="Pa", bounds=(-10.0, 10.0)),),
)
report = verify_external_model(model, schema)
print(report.status, f"coverage {report.coverage:.0%} ({len(report.ran)} of {len(report.results)} checks ran)")
for row in report.results:
    print(f"  {row.status:<7} {row.name:<22} {row.message[:70]}")
```

**What to expect.** `callable | finite differences | pass`, then four `pass` rows (output shape, finite outputs, determinism, units) and two `not run` ones that are the honest answer rather than a defect: the gradient check has no second derivative source to compare against when the adapter declares finite differences, and the stateful protocol check has no state to follow. Then `analytic | pass` for the torch adapter, whose Jacobian came from autograd and was compared with central differences — and `[[[1.0, 2.0]], [[1.0, 2.0]], [[1.0, 2.0]]]` for the black-box Jacobian, which is the correct gradient of `u + 2v` obtained by differencing. A torch model whose analytic Jacobian is replaced by zeros fails that check; the claim is tested, not trusted. Frameworks that run in float32 (keras, jax) are probed at step `1e-3`, because the default `1e-6` is below float32 resolution and fails spuriously.

**Where it lives**

- `pinneapple_veriphysics/model_adapter.py` — `ModelContract`, `PhysicsModel`, the seven `from_*` constructors, `require_safe_artifact`, `SAFE_ARTIFACTS`, `UnsafeArtifact`, `from_onnx_file`, `check_model`, `DEFAULT_STEP`.
- `pinneapple_veriphysics/access.py` — `ModelAccess`, `access`, `enabled`, `describe`: the capability descriptor that decides which checks run.
- `pinneapple_veriphysics/check_record.py` — `CheckReport`, `CheckResult`; `pinneapple_veriphysics/findings.py` — `PASS`, `FAIL`, `WARNING`, `NOT_RUN`.
- Tests: `tests/test_external_model_adapters.py` (one per framework, the honest-gradient test, and the artifact refusals), `tests/test_model_access.py`.

*Template: [19-universal-external-model-adapter.md](19-universal-external-model-adapter.md)*

## 20 · Uncertainty quantification engine

**What it answers.** Uncertainty quantification: ensembles, MC dropout, conformal.

The package holds fifteen uncertainty estimators and they are not interchangeable: some measure the spread of the data (aleatoric), some what the model does not know (epistemic), some a propagated quantity that is neither. A number with no label is read as whichever of the three the reader expected, and the three answer different questions about whether collecting more data would help. `pinneapple_analysis.uncertainty.inventory` — reachable as `pp.uq` — lists every method with its label, its implementation and a *measured* availability, and `Estimate` is a number that carries its label. Reach for it when you are about to report an uncertainty and have not decided which kind it is.

```python
from pinneapple_analysis.uncertainty.inventory import (
    KINDS, Estimate, available, by_kind, combine, inventory, unavailable,
)

listing = inventory()
print(len(listing), "methods,", len(available()), "available here:", unavailable() or "none missing")
for kind in KINDS:
    print(f"  {kind:<10} {by_kind(kind)}")

aleatoric = Estimate(value=12.4, std=0.3, kind="aleatoric", method="conformal", unit=" mm")
epistemic = Estimate(value=12.4, std=0.5, kind="epistemic", method="ensemble", unit=" mm")
print(aleatoric.label())
try:
    combine(aleatoric, epistemic)
except ValueError as refusal:
    print("refused:", str(refusal)[:70])
print("total:", combine(aleatoric, epistemic, assume_independent=True).label())
```

```python
import numpy as np

from pinneapple_analysis.uncertainty.tolerance import propagate

# Hagen-Poiseuille: dp = 128 mu L Q / (pi D^4), mu = 0.9 Pa s, Q = 0.01 m3/s
model = lambda X: 128.0 * 0.9 * 0.01 * X[:, 1] / (np.pi * X[:, 0] ** 4)
result = propagate(model, nominal=[0.05, 2.0], tolerances=[0.001, 0.02], n=4000, seed=0)
print(f"dp {result.mean[0]:.0f} Pa +- {result.std[0]:.1f} Pa over {result.n} samples")
print({f"{level:.0f}%": round(float(value[0]), 1) for level, value in result.percentiles.items()})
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

**What to expect.** `15 methods, 15 available here: none missing`, then the three labels with their methods — `aleatoric` gets `aleatoric_head`, `conformal`, `quantile`; `epistemic` gets `ensemble`, `gp`, `mc_dropout`; `total` takes the remaining nine. Availability is resolved with `importlib` at call time, so a method whose optional dependency is absent is reported unavailable with the reason instead of being declared. Then `12.4  mm ± 0.3  mm (aleatoric: the spread of the data itself; more data does not remove it)`, the refusal `combining aleatoric, epistemic estimates in quadrature assumes they ar…`, and — with the assumption stated — a `total` estimate of `12.4  mm ± 0.583…  mm` (the quadrature sum of 0.3 and 0.5).

**Where it lives**

- `pinneapple_analysis/uncertainty/inventory.py` — `KINDS`, `MEANING`, `Method`, `INVENTORY` (15 entries), `inventory`, `available`, `unavailable`, `by_kind`, `resolve`, `Estimate`, `combine`.
- `pinneapple_analysis/uncertainty/tolerance.py` — `propagate`, `propagate_space`, `src`; Monte Carlo, Latin hypercube and scrambled Sobol through the same `_evaluate`.
- The estimators themselves: `aleatoric.py`, `quantile.py`, `conformal.py`, `ensemble.py`, `mc_dropout.py`, `pce.py`, `resampling.py`, `decomposition.py`, `gum.py`; `pinneapple_analysis/bayesopt.py` for the GP posterior.
- Tests: `tests/test_uncertainty_inventory.py`.

*Template: [20-uncertainty-quantification-engine.md](20-uncertainty-quantification-engine.md)*

## 21 · Uncertainty calibration and propagation

**What it answers.** Calibrating and propagating uncertainty up to the quantity the client reads.

Two numbers decide whether an interval may be quoted: the coverage it actually delivers and the width it had to grow to deliver it. Reported apart, either one can be made to look good — coverage by widening, width by claiming more certainty than the model has. `pinneapple_analysis.uncertainty.calibration_report` prints them together and admits a level only when it lies inside the exact two-sided binomial interval of the observed coverage; `gum.py` is the arithmetic half, the GUM budget with a coverage factor chosen by degrees of freedom. Reach for the first before quoting a prediction interval, and for the second when the uncertainty has sources rather than a variance.

```python
from pinneapple_analysis.uncertainty.gum import Contribution, budget, combined, coverage_factor

components = [Contribution("resolution", 0.5), Contribution("calibration", 1.2, dof=4),
              Contribution("repeatability", 0.05, sensitivity=10.0, dof=9)]
table = budget(components, confidence=0.95, dof=9)
print(f"uc {table['uc']:.6f}  k {table['k']:.6f}  U {table['U']:.6f} at {table['confidence']:.0%}")
for row in table["components"]:
    print(f"  {row['source']:<14} u {row['standard']:<6} c {row['sensitivity']:<5} "
          f"c*u {row['weighted']:.4f}  {row['share']:.1%}")

print(coverage_factor(0.95), coverage_factor(0.95, dof=9))
try:
    combined(components, correlated=True)
except ValueError as refusal:
    print("refused:", str(refusal)[:70])
```

```python
import numpy as np

from pinneapple_analysis.uncertainty.calibration_report import compare, report

rng = np.random.default_rng(0)
mean = rng.normal(size=2000)
truth = mean + rng.normal(size=2000)
honest = report(mean, truth, np.ones_like(mean))            # the width the data actually has
overconfident = report(mean, truth, np.full_like(mean, 0.5))  # half of it
print("calibrated:", honest.calibrated, overconfident.calibrated)
for row in honest.levels:
    print(" ", row.describe())

difference = compare(overconfident, honest)
print("improved", difference["improved"], "| width grew", difference["width_grew"],
      "| ratios", [round(row["width_ratio"], 2) for row in difference["rows"]])
```

**What to expect.** `uc 1.392839  k 2.262157  U 3.150820 at 95%` — `u_c` is the root sum of squares of the sensitivity-weighted components, and `k` is Student's t at 9 degrees of freedom, not 1.96. Then the budget rows sorted by share, with `calibration` at 74.2 % and the other two at 12.9 % each. The last two lines show the difference the degrees of freedom make: `1.9599639845 2.2621571627982027`. `combined(..., correlated=True)` raises rather than dropping the covariance terms — `a correlated budget needs the covariance terms, which this function does not take` — because a `u_c` computed without them is smaller than the truth, which is the wrong direction for an uncertainty to be wrong in.

**Where it lives**

- `pinneapple_analysis/uncertainty/gum.py` — `Contribution`, `combined`, `coverage_factor`, `expanded`, `budget`; normal `k` from the library's own table, Student-t from the regularized incomplete beta.
- `pinneapple_analysis/uncertainty/calibration_report.py` — `LEVELS`, `LevelReport`, `CalibrationReport`, `report`, `compare`.
- `pinneapple_analysis/uncertainty/interval_admission.py` — `coverage_lower_bound`, the binomial admission rule.
- `pinneapple_analysis/uncertainty/recalibration.py` — `VarianceScaling`, `TemperatureScaling`; the scaling that reaches any coverage by inflating, which is why `compare` prints the width.
- Tests: `tests/test_uncertainty_budget.py` (29 tests, including `k` against the published table and a bisection reference for the t quantile), `tests/test_calibration_report.py`.

*Template: [21-uncertainty-calibration-and-propagation.md](21-uncertainty-calibration-and-propagation.md)*

## 22 · Unified inverse API

**What it answers.** Parameter and field inversion behind one API.

`pinneapple_analysis.inverse_problems.studio` already has the front door — `InverseProblem`, `solve_inverse`, `compare_methods`, `available_methods` — but it wants a `ForwardModel`, and what a caller actually has is a solver result, a trained surrogate, a PINN, a saved model file, or a function written in a notebook. `pinneapple_analysis.inverse_problems.selection` adapts all five (`forward`, detecting the kind by capability rather than by type), assembles the problem from the observations (`build`), and names which of the five explicit inputs is missing (`check`). Reachable as `pp.inverse`. Reach for it when you have data and a model and want to know what it costs to state the inverse problem properly before any estimator runs.

```python
import tempfile
from pathlib import Path

import numpy as np
import torch

from pinneapple_analysis.inverse_problems.forward import Observations, Parameter
from pinneapple_analysis.inverse_problems.selection import KINDS, build, check, forward

observations = Observations({"x": np.array([1.0, 2.0, 3.0])}, 0.01,
                            observable=np.array(["y"] * 3), values=np.array([2.0, 4.0, 6.0]))

def k_times_x(theta, columns):
    return theta["k"] * columns["x"]

class SolverResult:
    def predict_fn(self, matrix, **theta):
        return matrix[:, 0] * theta["k"]

class TrainedSurrogate:
    def predict(self, matrix, **theta):
        return matrix[:, 0] * theta["k"]

folder = Path(tempfile.mkdtemp())
dense = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad():
    dense.weight.fill_(2.0)
torch.jit.trace(dense, torch.zeros(3, 1)).save(str(folder / "model.ptc"))

for label, source in (("function", k_times_x), ("solution", SolverResult()),
                      ("surrogate", TrainedSurrogate()), ("file", folder / "model.ptc")):
    print(f"{label:<10} -> {type(forward(source, name=label)).__name__}")
print(sorted(KINDS))

problem = build(k_times_x, observations, [Parameter("k", 1.0, 0.1, 10.0)], name="linear")
print(problem.model.inputs, problem.model.outputs, check(problem))

problem.observations.sigma = np.array([0.01, 0.0, 0.01])
print(check(problem))
```

**What to expect.** Four sources and one destination: `function -> CallableModel`, `solution -> CallableModel`, `surrogate -> CallableModel`, `file -> CallableModel`, and `['file', 'forward_model', 'function', 'solution', 'surrogate']` for the five kinds the module documents. A plain `ForwardModel` is passed through unchanged; something with no `predict_fn`, no `predict` and no `__call__` is refused rather than guessed at. Then `['x'] ['y'] []` — `build` fills the columns and observables from the observations, which is where they are actually known, and a well-stated problem passes the check. Then the check's finding once a sigma is zeroed: `['every measurement needs a positive, finite sigma; 1 do not have one']`. The five explicit inputs are observations, unknowns, priors, bounds and measurement uncertainty; a problem that leaves one defaulted is reported rather than run with a silent assumption.

**Where it lives**

- `pinneapple_analysis/inverse_problems/selection.py` — `KINDS`, `forward`, `build`, `check`, `select`, `solve_auto`, `Selection`, `Unidentifiable`.
- `pinneapple_analysis/inverse_problems/forward.py` — `ForwardModel`, `CallableModel`, `Observations`, `Parameter`, `ParameterSet`.
- `pinneapple_analysis/inverse_problems/studio.py` — the existing front door: `InverseProblem`, `solve_inverse`, `compare_methods`, `available_methods`. The module above adapts into it and does not replace it.
- `pinneapple_analysis/inverse_problems/identifiability.py` — `analyze_identifiability`, used by `select`.
- Tests: `tests/test_inverse_selection.py` (including `::test_the_package_already_had_a_front_door_and_this_module_does_not_replace_it`).

*Template: [22-unified-inverse-api.md](22-unified-inverse-api.md)*

## 23 · Automatic inverse method selection

**What it answers.** Automatic choice of the inverse method, with the reason for each candidate.

Every estimator in `pinneapple_analysis.inverse_problems` will happily return a number for a parameter the data cannot see, and that number gets quoted. `selection.select` assesses identifiability *before* choosing a method and refuses the problem instead of solving it; when the problem is solvable it returns the method plus the sentence that chose it and the identifiability report attached. `solve_auto` is `select` followed by `solve_inverse`, raising `Unidentifiable` rather than returning a value nobody should quote. Reachable as `pp.inverse`. Reach for it instead of picking a method by name — the refusal is the reason the module exists.

```python
import numpy as np

from pinneapple_analysis.inverse_problems.forward import Observations, Parameter
from pinneapple_analysis.inverse_problems.selection import Unidentifiable, build, select, solve_auto

def observations(values=(2.0, 4.0, 6.0)):
    return Observations({"x": np.array([1.0, 2.0, 3.0])}, 0.01, observable=np.array(["y"] * 3),
                        values=np.array(values))

identified = build(lambda theta, inputs: theta["k"] * inputs["x"], observations(),
                   [Parameter("k", 1.0, 0.1, 10.0)], name="linear")
selection = select(identified)
print(selection.method, "|", selection.rationale)
print("identifiability rank", selection.identifiability.rank, "of", selection.identifiability.n_parameters)
print("k =", solve_auto(identified)["theta"]["k"])

confounded = build(lambda theta, inputs: theta["a"] * theta["b"] * inputs["x"], observations(),
                   [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0)])
print(select(confounded).describe()[:100])
try:
    solve_auto(confounded)
except Unidentifiable as refusal:
    print("raised:", refusal.selection.reason[:75])

underdetermined = build(
    lambda theta, inputs: theta["a"] * inputs["x"] + theta["b"] * inputs["x"] ** 2 + theta["c"],
    Observations({"x": np.array([1.0, 2.0])}, 0.01, observable=np.array(["y"] * 2),
                 values=np.array([2.0, 4.0])),
    [Parameter("a", 1.0, 0.1, 10.0), Parameter("b", 1.0, 0.1, 10.0), Parameter("c", 0.5, 0.1, 10.0)])
print(select(underdetermined).refused, "| with the prior allowed:", select(underdetermined,
                                                                          allow_regularised=True).method)
```

**What to expect.** `least_squares | 1 unknown(s) against 3 measurement(s) on a cheap model: least squares uses the structure the problem has, with a finite-difference Jacobian`, then `identifiability rank 1 of 1`, then the recovered `k = 2.0`. The confounded problem `a * b * x` is refused and the reason names the parameters and the rank: `refused: a, b cannot be determined from these measurements (rank 1 of 2); no method will produce a v…`, and `solve_auto` raises with the same sentence. The last line is the other boundary: `True | with the prior allowed: bayesian` — three unknowns against two measurements are refused by default, because the answer would be the prior's rather than the measurement's, and `allow_regularised=True` runs the Bayesian method and says so in the rationale.

**Where it lives**

- `pinneapple_analysis/inverse_problems/selection.py` — `select`, `solve_auto`, `Selection` (`method`, `rationale`, `refused`, `reason`, `identifiability`, `describe`), `Unidentifiable`.
- `pinneapple_analysis/inverse_problems/identifiability.py` — `analyze_identifiability`: structural rank, profile and posterior off, which is what `select` runs first.
- `pinneapple_analysis/inverse_problems/studio.py` — `solve_inverse`, the estimator `solve_auto` calls with the chosen method and the identifiability report.
- `scripts/identifiability_recovery.py` — the same check as a script.
- Tests: `tests/test_inverse_selection.py` — `::test_an_unidentifiable_problem_is_refused_and_the_reason_names_the_parameters`, `::test_solve_auto_raises_rather_than_returning_a_number_for_an_unidentifiable_problem`, `::test_more_unknowns_than_measurements_is_refused_by_default`, `::test_the_regularised_route_is_available_when_the_caller_asks_for_it`.

*Template: [23-automatic-inverse-method-selection.md](23-automatic-inverse-method-selection.md)*

## 24 · Inverse design and optimization

**What it answers.** Inverse design and optimization over the surrogate.

A design study whose answer is the **reference's** measurement, not the surrogate's guess, and whose feasibility includes what the shop floor can build. Reach for it when a front of candidates has to become a design you can defend: the surrogate proposes, a higher-fidelity evaluator measures, and a candidate survives only if that evaluator found it feasible. The namespace is `pp.design_opt` (the door onto `pinneapple_design.design_optimizer`); `pp.design(text, answers=...)` is the same engine reached from a sentence through a deterministic parser, with an optional `IntentLLM` behind it.

```python
import numpy as np

import pinneapple as pp
from pinneapple_design.design_optimizer.manufacturing import Manufacturing, Rule

space = pp.design_opt.DesignSpace([pp.design_opt.Variable("wall", 0.0005, 0.006, unit="m"),
                                   pp.design_opt.Variable("length", 0.05, 0.4, unit="m")])

# the surrogate under-predicts stress by half, so its idea of feasible is optimistic
surrogate = pp.design_opt.FunctionEvaluator(
    lambda X: {"mass": X[:, 0] * X[:, 1] * 7800.0 * 1.1,
               "deflection": X[:, 1] ** 3 / X[:, 0],
               "stress": 5e4 / X[:, 0]},
    ["mass", "deflection", "stress"], name="surrogate", fidelity="surrogate")
reference = pp.design_opt.FunctionEvaluator(
    lambda X: {"mass": X[:, 0] * X[:, 1] * 7800.0,
               "deflection": X[:, 1] ** 3 / X[:, 0],
               "stress": 1e5 / X[:, 0]},
    ["mass", "deflection", "stress"], name="reference", fidelity="reference")

shop = Manufacturing((Rule("minimum", ("wall",), value=0.0005, unit="m", label="minimum wall"),))
problem = pp.design_opt.DesignProblem(
    "bracket", space, [pp.design_opt.Objective("mass"), pp.design_opt.Objective("deflection")],
    [pp.design_opt.Constraint("stress", upper=5e7)], surrogate, manufacturing=shop)
evaluations = problem.evaluate(space.sample(200, seed=3))

selection = pp.design_opt.verify.select_verified(problem, evaluations, reference, n=3)
for design in selection.designs:
    print("selected", {k: round(v, 5) for k, v in design["params"].items()},
          "reference", {k: round(v, 3) for k, v in design["reference"].items()},
          "surrogate mass", round(design["surrogate"]["mass"], 3))
for design in selection.rejected:
    print("rejected", round(design["params"]["wall"], 5), "-", design["status"], "-", design["why"])
```

```python
import pinneapple as pp
from pinneapple_design.design_optimizer.manufacturing import Manufacturing, Rule
from pinneapple_design.design_optimizer.verify import SelectionRefused

shop = Manufacturing((Rule("minimum", ("wall",), value=0.002, unit="m", label="minimum wall"),
                      Rule("step", ("wall",), value=0.001, unit="m", label="plate comes in 1 mm steps")))
for wall in (0.001, 0.0025, 0.003):
    print(wall, "->", shop.reasons({"wall": wall, "length": 0.1}) or ["makeable"])

space = pp.design_opt.DesignSpace([pp.design_opt.Variable("wall", 0.002, 0.006, unit="m")])
surrogate = pp.design_opt.FunctionEvaluator(lambda X: {"mass": 780.0 * X[:, 0]}, ["mass"],
                                            name="surrogate", fidelity="surrogate")
problem = pp.design_opt.DesignProblem("wall only", space, [pp.design_opt.Objective("mass")], [], surrogate)
evaluations = problem.evaluate(space.sample(20, seed=0))


def solver_did_not_start(X):
    raise RuntimeError("the solver did not start")


broken = pp.design_opt.FunctionEvaluator(solver_did_not_start, ["mass"], name="broken reference",
                                         fidelity="reference")
try:
    pp.design_opt.verify.require_verified(problem, evaluations, broken)
except SelectionRefused as refused:
    print("refused:", refused.reasons[0].split(": ")[-1])
```

**What to expect.** One selected design and two rejected ones over 200 sampled candidates: `selected {'wall': 0.00527, 'length': 0.05503} reference {'mass': 2.263, 'deflection': 0.032, 'stress': 18970356.051} surrogate mass 2.489` — the entry carries `reference`'s own outputs with the surrogate's beside them, so the 10 % mass gap is on the answer rather than hidden by it — then two `rejected ... rejected by reference ... the reference found this design infeasible`: the thin walls the surrogate called feasible. Nothing in `designs` was not measured by the reference.

**Where it lives**

- `pinneapple_design/design_optimizer/study.py` — `DesignProblem` (with `manufacturing=`), `DesignSpace`, `Variable`, `Objective`, `Constraint`, `FunctionEvaluator`, `Evaluations.feasible`.
- `pinneapple_design/design_optimizer/manufacturing.py` — `Rule` (`minimum`, `maximum`, `step`, `ratio`, `smoothness`) and `Manufacturing`; each rule returns a normalised violation for the optimiser and a sentence in its own words for a reader.
- `pinneapple_design/design_optimizer/verify.py` — `select_candidates`, `verify_candidates`, `select_verified`, `require_verified`, `SelectionRefused`, `GPSurrogate`, `surrogate_assisted` (active learning against the reference).
- `pinneapple/__init__.py` — `pp.design_opt` (this engine) and `pp.design` (the text door, onto `pinneapple_design.intent`).
- Tests: `tests/test_inverse_design.py` (19 tests: the two criteria and the five rule kinds).

*Template: [24-inverse-design-and-optimization.md](24-inverse-design-and-optimization.md)*

## 25 · Unified Digital Twin API

**What it answers.** The digital twin: state, prediction and assimilation in one object.

One object with the whole lifecycle: `create`, `update`, `predict`, `simulate`, `visualize`, `validate`, `save`, `load`. A twin used to be two objects — a runtime fed by sensors and a calibrated package with a validity envelope — and neither could answer the other's verbs. `pp.twin.Twin` holds one of each and delegates, and it refuses a verb by name when the half that answers it is absent, rather than returning an empty dict that reads like a pass. The namespace is `pp.twin` (`pinneapple.twin`), a door onto `pinneapple_systems.digital_twin`.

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

**What to expect.** `{'create': True, 'update': True, 'predict': True, 'simulate': True, 'visualize': True, 'validate': True, 'save': True, 'load': True}`, then `['coords', 'fields', 'metadata', 'residuals', 'timestamp']`, `2`, `[77.0, 74.15, 71.44]` (the plant cooling itself), `True True`, `False` (the scenario leaves the envelope), and `['package', 'runtime', 'runtime_needs_model']`. A runtime's model is code, so `load` says it was rebuilt from the `model=` handed back to it rather than unpickled from the file.

**Where it lives**

- `pinneapple_systems/digital_twin/api.py` — `Twin` (the eight verbs, `capabilities()`, `Twin.build`, `save`/`load`) and `TwinIncomplete`, the refusal.
- `pinneapple_systems/digital_twin/twin.py` — `DigitalTwin`, the runtime half; `feed()` is the public path its streaming loop takes.
- `pinneapple_systems/digital_twin/builder.py` — `build_twin` and `ValidityEnvelope`: the calibrated half, its fitting structures (`linear`, `power_law`, `stationary_gain`) and the box it is valid inside.
- `pinneapple/twin.py` — the `pp.twin` namespace; `pp.dt` is the wider runtime (streams, monitoring, prognostics).
- Tests: `tests/test_twin_lifecycle.py` (9, the two criteria), `tests/test_digital_twin_builder.py`, `tests/test_digital_twin_streams_live.py`.

*Template: [25-unified-digital-twin-api.md](25-unified-digital-twin-api.md)*

## 26 · Data assimilation and sensor integration

**What it answers.** Data and sensor assimilation, including a sensor that arrives out of order.

A filter you can check, and a sensor stream whose every value says where it came from. Two questions are settled here and neither is settled by running the code: *is the estimate right* — answered against the exact linear-Gaussian posterior rather than against the filter itself — and *is this number a measurement* — answered by labelling every instant `observed`, `filled` or `gap` instead of filling holes with zeros. The estimator is `pinneapple_analysis.state_estimation`; the ingestion half is reached through `pp.dt` (`pinneapple_systems.digital_twin.ingest`).

```python
import numpy as np

from pinneapple_analysis.state_estimation import (
    LinearGaussian,
    compare,
    filter_trajectory,
    require_agreement,
    trajectory,
)
from pinneapple_analysis.state_estimation.reference import ReferenceDisagreement

F = np.array([[1.0, 0.1], [0.0, 1.0]])          # a constant-velocity state
H = np.array([[1.0, 0.0]])                      # position is measured
Q, R = np.diag([1e-4, 1e-4]), np.array([[1e-2]])

rng = np.random.default_rng(7)
state, observations = np.array([0.0, 1.0]), []
for _ in range(12):
    state = F @ state + rng.normal(0.0, 0.01, 2)
    observations.append(H @ state + rng.normal(0.0, 0.1, 1))
observations = np.array(observations)
observations[3] = np.nan                         # two instants with no measurement at all
observations[4] = np.nan

model = LinearGaussian(F=F, H=H, Q=Q, R=R)
exact = trajectory(model, observations, x0=[0.0, 0.0], P0=np.eye(2))     # one linear solve, no gain
result = compare(filter_trajectory(model, observations, x0=[0.0, 0.0], P0=np.eye(2)), exact)
print(exact.n_observed, exact.n_missing, result.passed, f"{result.max_state_error:.1e}", f"{result.max_cov_error:.1e}")

wrong = LinearGaussian(F=F, H=H, Q=100.0 * Q, R=R)      # a filter with the wrong process noise
caught = compare(filter_trajectory(wrong, observations, x0=[0.0, 0.0], P0=np.eye(2)), exact)
print(caught.passed, f"{caught.max_cov_error:.3f}")
try:
    require_agreement(caught)
except ReferenceDisagreement as refused:
    print(str(refused).split(":")[0])
```

```python
import numpy as np

import pinneapple as pp

grid = pp.dt.Grid(0.0, 1.0, 8)                                  # eight 1 s steps, t = 0..7
truth = np.linspace(20.0, 24.0, 8)
readings = [(t, float(v) + 0.5 + 0.1 * t) for t, v in zip(grid.times, truth)]
readings[2] = (readings[2][0], None)                            # a datapoint that arrived empty

aligned = pp.dt.align(readings, grid, method="linear")
print(list(map(str, aligned.source)))
print({key: aligned.report[key] for key in ("n_observed", "n_filled", "n_missing_value")})

reference = pp.dt.align([(t, float(v)) for t, v in zip(grid.times, truth)], grid)
drift = pp.dt.detect_drift(aligned, reference)
print(drift.kind, round(drift.offset, 3), round(drift.rate, 3), drift.n, f"{drift.residual_rmse:.1e}")
corrected = pp.dt.correct_drift(aligned, drift)
print(f"{float(np.nanmax(np.abs(corrected.values - truth))):.1e}", list(map(str, corrected.source)))
print(pp.dt.summarise(corrected)[:70])
print({name: capability.state for name, capability in pp.dt.capabilities().items()})
```

**What to expect.** `10 2 True 1.6e-13 9.3e-14` — ten measured instants, two predictions, and agreement with the exact posterior at round-off, so the two sides solved the same problem. The comparison has teeth: `False 0.201` and a `ReferenceDisagreement` whose first line is `filter DISAGREES with the exact posterior over 12 steps`, with the state error, the covariance error and the tolerance after it. A gap is not an observation on either side: the reference omits it and the filter predicts without updating.

**Where it lives**

- `pinneapple_analysis/state_estimation/reference.py` — `LinearGaussian`, `trajectory` (filter and smoother modes), `compare`, `require_agreement`, `ReferenceDisagreement`.
- `pinneapple_analysis/state_estimation/` — `ExtendedKalmanFilter`, `UnscentedKalmanFilter`, `EnsembleKalmanFilter`, `ParticleFilter` behind `filter_trajectory(method=...)`, and `StateEstimator` for the online case.
- `pinneapple_systems/digital_twin/ingest.py` — `Grid`, `Reading`, `align`, `detect_drift`, `correct_drift`, `ingest`, `capabilities`, `summarise`.
- `pinneapple_systems/digital_twin/io/stream.py` — MQTT, OPC-UA, Modbus, Kafka, HTTP and file-watch streams; `capabilities()` reports each as `ready`, `dependency_missing` or `not_implemented`.
- Tests: `tests/test_state_estimation_reference.py`, `tests/test_telemetry_ingest.py` (27 tests, including the end-to-end MQTT broker).

*Template: [26-data-assimilation-and-sensor-integration.md](26-data-assimilation-and-sensor-integration.md)*

## 27 · Hierarchical and multiphysics twins

**What it answers.** Hierarchical and multiphysics twins.

Components joined through ports that carry a quantity and a unit, each stepping at its own rate, each keeping the validation record it arrived with, and the interface measured rather than assumed. Reach for it when two solvers of different kinds have to be one model: the failure mode of a coupled run is not a wrong number on either side, it is a flux that does not balance at the seam. The namespace is `pp.multiphysics` (`pinneapple.multiphysics`), a door onto `pinneapple_simulation.multiphysics`.

```python
import numpy as np

import pinneapple as pp

pipe = pp.multiphysics.Component(
    "pipe", [pp.multiphysics.Port("q", "heat flux", "W/m2", "out")],
    step=lambda dt, inputs: {"q": 100.0}, rate=0.5,                  # steps every 0.5 s
    evidence={"bench": "ASTM C177", "error": 0.3})
wall = pp.multiphysics.Component(
    "wall", [pp.multiphysics.Port("q_in", "heat flux", "W/m2", "in"),
             pp.multiphysics.Port("T", "temperature", "K", "out")],
    step=lambda dt, inputs: {"T": 300.0 + 2.0 * inputs["q_in"]}, rate=1.0)

system = pp.multiphysics.System([pipe, wall], [("pipe.q", "wall.q_in")])
print(system.problems)                       # the wiring, before anything runs
print(system.order())                        # producers before consumers
result = system.run(until=2.0)
print(result["dt_base"], result["calls"], {name: round(value, 2) for name, value in result["state"].items()})
print(system.evidence(), system.validated())  # kept untouched -- composition validates nothing

measured = pp.multiphysics.System.conservation(
    np.array([0.0, 1.0, 2.0, 3.0]),          # 3 source cells
    np.linspace(0.0, 3.0, 7),                # 6 target cells: not a refinement of the source
    np.array([2.0, 5.0, 1.0]))
print(measured["conserved"], measured["conservation_error"], measured["integral_before"],
      measured["integral_after"], measured["linear_l1"])
```

```python
import pinneapple as pp

pipe = pp.multiphysics.Component("pipe", [pp.multiphysics.Port("q", "heat flux", "W/m2", "out")],
                                 step=lambda dt, inputs: {"q": 100.0})
imperial = pp.multiphysics.Component("wall", [pp.multiphysics.Port("q_in", "heat flux", "BTU/(h ft2)", "in")])
for problem in pp.multiphysics.System([pipe, imperial], [("pipe.q", "wall.q_in")]).problems:
    print(problem)

starved = pp.multiphysics.System([pp.multiphysics.Component(
    "wall", [pp.multiphysics.Port("q_in", "heat flux", "W/m2", "in")],
    step=lambda dt, inputs: {"T": inputs["q_in"]})], [])
print(starved.problems, starved.traces["unused_outputs"])
```

**What to expect.** `[]` for the wiring, `['pipe', 'wall']` for the order, then `0.5 {'pipe': 4, 'wall': 2} {'pipe.q': 100.0, 'wall.q_in': 100.0, 'wall.T': 500.0}`: the run advances on the smallest component rate and each component steps when its own interval is due, so the wall that steps at 1 s is called twice in 2 s. `evidence()` hands back `{'pipe': {'bench': 'ASTM C177', 'error': 0.3}, 'wall': None}` and `validated()` says `{'pipe': True, 'wall': False}` — a component nobody validated stays visible through composition. The interface report is `True 0.0 8.0 8.0 0.25`: the integral is conserved exactly across two discretisations that share no interior boundary, and the first-order error is stated rather than promised.

**Where it lives**

- `pinneapple_simulation/multiphysics/components.py` — `Port` (quantity, unit, direction, `matches()`), `Component` (ports, step, rate, evidence), `System` (`check`, `order`, `run`, `evidence`, `validated`, `conservation`), `PortMismatch`.
- `pinneapple_simulation/multiphysics/transfer.py` — the conservative overlap transfer `conservation()` wraps.
- `pinneapple_systems/cosimulation/` — the graph and engine for the cases that need a co-simulation loop.
- `pinneapple/multiphysics.py` — the `pp.multiphysics` namespace.
- Tests: `tests/test_multiphysics_components.py` (15).

*Template: [27-hierarchical-and-multiphysics-twins.md](27-hierarchical-and-multiphysics-twins.md)*

## 28 · Unified visualization API

**What it answers.** Visualisation: the field, a solution comparison, and what this installation can render.

One call for a field: `render_field` takes scalar, vector or tensor data on a 1-D, 2-D or 3-D domain, writes the picture and the VTU of the same numbers, and can do it for a trajectory. Beside it, `verify` reopens the artifact and measures whether it holds the data — a blank PNG, a VTU with the wrong arrays or a one-frame MP4 open fine and are reported as failures. The namespace is `pp.visualize` (`pinneapple.visualize`), a door onto `pinneapple_tools.visualization`.

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp

folder = Path(tempfile.mkdtemp())


def plate(points):                       # a two-component field on [0, 1]^2
    return np.column_stack([np.cos(2.5 * points[:, 0]) * points[:, 1], np.sin(points[:, 1])])


written = pp.visualize.render_field(plate, {"x": (0.0, 1.0), "y": (0.0, 1.0)},
                                    out=folder / "plate", field_names=("u", "v"))
print(written["kind"], written["n_points"])       # the width of the data decides: 2 columns is a vector
print({name: [round(bound, 3) for bound in span] for name, span in written["range"].items()})

mesh = pp.visualize.verify(folder / "plate.vtu")
print(mesh.ok, mesh.facts["n_points"], mesh.facts["arrays"])
picture = pp.visualize.verify(folder / "plate.png")
print(picture.ok, picture.facts["n_colors"] > 8, picture.facts["std"] > 1.0)
```

```python
import shutil
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp

folder = Path(tempfile.mkdtemp())


def wave(t):
    return lambda points: np.column_stack([np.cos(2.5 * points[:, 0] - t) * points[:, 1]])


written = pp.visualize.render_field(
    None, {"x": (0.0, 1.0), "y": (0.0, 1.0)}, out=folder / "wave", n=1024,
    trajectory=[wave(t) for t in (0.0, 0.5, 1.0)], times=(0.0, 0.5, 1.0), fps=6)
print(len(written["frames"]), sorted(written))
print(pp.visualize.verify(written["gif"]).facts["frames"])
if shutil.which("ffmpeg"):
    print(pp.visualize.verify(written["mp4"]).facts["codec"], pp.visualize.verify(written["mp4"]).facts["frames"] > 1)
else:
    print("ffmpeg is not on PATH here, so no MP4 is written and none is claimed")
```

**What to expect.** `vector 4096` and the ranges `{'u': [-0.801, 1.0], 'v': [0.0, 0.841]}` — `kind="auto"` read the width of the data, and an explicit `kind=` would override it — then `True 4096 ['u', 'v']`, because the VTU carries both components on every point and not only the magnitude that was drawn, and `True True True` for the PNG: it holds thousands of distinct colours, so it is a field and not a canvas.

**Where it lives**

- `pinneapple_tools/visualization/fields.py` — `render_field`, `write_vtu`, the 1-D/2-D/3-D handling and `_field_kind` (the width-to-kind rule).
- `pinneapple_tools/visualization/artifacts.py` — `verify` (PNG, GIF, MP4, VTU, GLB, glTF, HTML, JSON) and `verify_in_browser`; `ArtifactCheck.describe()` is the verdict in one line.
- `pinneapple/visualize.py` — the `pp.visualize` namespace; `pp.viz.field_view` remains the higher-level door for a mesh and its named fields.
- Tests: `tests/test_visualization_artifacts.py` (14), including the cases that prove the checks fail on a blank PNG, a degenerate GLB and a VTU that does not hold what was written.

*Template: [28-unified-visualization-api.md](28-unified-visualization-api.md)*

## 29 · Blender and Three.js integration

**What it answers.** Blender and Three.js from the same scene.

Two ways out of the library into a viewer: a self-contained Three.js page for a mesh and its fields, and a numbered `.ply` sequence Blender imports natively as an animation. Both sides are checked by reopening the artifact — the page in headless Chromium with the screenshot measured, the GLB by parsing its container and the extent each accessor declares — so "it exported" is never the claim. The Three.js half is `pinneapple_tools.visualization.studio` behind `pp.visualize.verify`/`verify_in_browser`; the Blender half is `pinneapple_blender`.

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

```python
import tempfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_tools.visualization.studio.scene import Scene, Surface
from pinneapple_tools.visualization.studio.web import web_viewer

n = 12
x, y = np.linspace(0.0, 2.0, n), np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x, y, indexing="ij")
vertices = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
faces = []
for i in range(n - 1):
    for j in range(n - 1):
        a = i * n + j
        b, c, d = a + 1, a + n, a + n + 1
        faces += [[a, b, d], [a, d, c]]

folder = Path(tempfile.mkdtemp())
scene = Scene([Surface("plate", vertices, np.asarray(faces, dtype=np.int64), "copper",
                       fields={"pressure": np.cos(2.5 * X.ravel()) * Y.ravel()})])
page = web_viewer(scene, str(folder), single_file=True, filename="view.html")

check = pp.visualize.verify_in_browser(page, out_png=folder / "browser.png", size=(800, 600))
print(check.ok, check.facts.get("canvas"), check.facts.get("screenshot_colors", 0) > 8, check.problems)
```

```python
import shutil
import tempfile
from pathlib import Path

import numpy as np

import pinneapple_blender

folder = Path(tempfile.mkdtemp())
n = 20
x, y = np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x, y, indexing="ij")
points = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
frames = pinneapple_blender.export_trajectory(
    points, [np.sin(3.0 * X.ravel()) * np.cos(2.0 * Y.ravel() + 0.5 * t) for t in range(3)],
    str(folder), field_name="u")

header = Path(frames[0]).read_text().splitlines()[:2]
print(len(frames), Path(frames[0]).name, Path(frames[-1]).name, header)
print("u" in Path(frames[0]).read_text()[:300])

if shutil.which("blender"):                        # the second half of the bridge: a real Blender, headless
    blend = Path(pinneapple_blender.build_scene(str(folder), output_blend=str(folder / "scene.blend")))
    print(blend.name, blend.stat().st_size > 10_000)
else:
    print("blender is not on PATH here: build_scene() is the step this machine cannot run")
```

```python
import tempfile
from pathlib import Path

import numpy as np

from pinneapple_tools.visualization.studio import Scene, export_unity

grid = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
scene = Scene.from_arrays(grid, np.array([[0, 1, 2], [0, 2, 3]]), name="plate")
scene.surfaces[0].fields["PRESSURE"] = np.array([0.0, 250.0, 500.0, 750.0])
scene.labels["PRESSURE"] = "wall pressure (Pa)"

folder = Path(tempfile.mkdtemp()) / "unity"
export_unity(scene, str(folder), field="PRESSURE")
for path in sorted(folder.rglob("*")):
    if path.is_file():
        print(path.relative_to(folder))
```

**What to expect.** `True` for the page (three.js and the `pressure` payload are in it), then `True 144 [[0.0, 1.0, 2.0]]` — the file's vertex count is the plate's and its three spans are the plate's 2 x 1 x 0, which is what a degenerate export would fail — and `['plate']` from reading the GLB back.

**Where it lives**

- `pinneapple_tools/visualization/studio/web.py` — `web_viewer(..., single_file=True)`, the one-page Three.js viewer.
- `pinneapple_tools/visualization/studio/scene.py` — `Scene`, `Surface`, `to_glb`, `read_gltf`.
- `pinneapple_tools/visualization/artifacts.py` — `verify_in_browser` (playwright + Chromium), `verify` for `.glb`, `.gltf` and `.mp4` (ffprobe).
- `pinneapple_blender/export.py` — `write_ply`, `export_scene`, `export_trajectory` (pure Python + numpy); `pinneapple_blender/render.py` — `build_scene`, the subprocess bridge to a local Blender.
- Tests: `tests/test_browser_field_view.py` (5, including the browser run with no skip where Chromium is present), `tests/test_visualization_artifacts.py` for the GLB and MP4 checks.

*Template: [29-blender-and-three-js-integration.md](29-blender-and-three-js-integration.md)*

## 30 · Automated report engine

**What it answers.** The report with its evidence: every number traceable to its source.

One record, several formats, and a narrative that cannot change the record. `pp.report` is the door onto the three writers the library already had — the paperkit PDF, the autolab study report, the validation dossier — and `formats()` says which of PDF/HTML/Markdown/JSON/DOCX this installation can actually write rather than which it would like to. The namespace is `pp.report` (`pinneapple.report`), a door onto `pinneapple_tools.reporting`, `pinneapple_autolab.study.report` and `pinneapple_veriphysics.dossier`.

```python
import tempfile
import zipfile
from pathlib import Path

import pinneapple as pp

print({name: info["available"] for name, info in pp.report.formats().items()})

folder = Path(tempfile.mkdtemp())

paper = pp.report.Paper(title="Bracket verification", subtitle="run-17")
paper.section("Results")
paper.p("The reference measured a mass of 2.263 kg against the surrogate's 2.489 kg.")
pdf = paper.build(folder / "report.pdf")

document = pp.report.Docx(title="Bracket verification")
document.heading("Results", level=1)
document.paragraph("The reference measured a mass of 2.263 kg.")
document.table([["claim", "value"], ["mass", "2.263"], ["verdict", "pass"]])
docx = document.build(folder / "report.docx")

print(pdf.stat().st_size > 10_000, docx.stat().st_size > 500)
print(sorted(zipfile.ZipFile(docx).namelist()))
print(document.unsupported())
```

```python
import pinneapple as pp

evidence = pp.report.Evidence({
    "mass": pp.report.Claim("mass", 2.263, unit="kg", source="run-17", verdict="not_run"),
    "cells": pp.report.Claim("cells", 4096, source="mesh-3"),
})
narrative = pp.report.Narrative("The reference reached a mass of 2.263 kg on 4096 cells.", cites=("mass", "cells"))
print(pp.report.check_narrative(narrative, evidence))
print(pp.report.render_report(narrative, evidence).splitlines()[-2:])

wrong_number = pp.report.Narrative("The reference reached a mass of 2.489 kg.", cites=("mass",))
print(pp.report.check_narrative(wrong_number, evidence))
approval = pp.report.Narrative("The surrogate design was validated.", cites=("mass",))
print(pp.report.check_narrative(approval, evidence))
try:
    pp.report.render_report(approval, evidence)
except Exception as refused:
    print(type(refused).__name__, "-", str(refused).splitlines()[0])
```

**What to expect.** `{'pdf': True, 'html': True, 'markdown': True, 'json': True, 'docx': True}` — every format the phase claims, measured here rather than assumed. Both files are written into a temporary directory: the PDF through reportlab, the DOCX by writing the three OOXML parts as a zip (`[Content_Types].xml`, `_rels/.rels`, `word/document.xml`), so `True True` and that three-part list. `unsupported()` names what the DOCX writer does not produce — `('images', 'footnotes', 'styles', 'headers', 'footers', 'hyperlinks')` — so a caller needing one finds out before shipping the document.

**Where it lives**

- `pinneapple/report.py` — the `pp.report` namespace: `formats`, `writers`, `Paper`, `Docx`, `write_report`, `Evidence`, `Claim`, `Narrative`, `check_narrative`, `render_report`.
- `pinneapple_tools/reporting/paperkit.py` — the A4 PDF builder and the figure style used across the repository.
- `pinneapple_tools/reporting/evidence_bound.py` — `Claim`/`Evidence`/`Narrative`, `check`, `require`, `render`, `unmentioned`; the record is frozen and the table is generated from it.
- `pinneapple_tools/reporting/docx.py` — `Docx` (three OOXML parts, no dependency), `read_text`, `unsupported()`.
- Tests: `tests/test_evidence_bound_report.py`, `tests/test_result_contract_and_namespaces.py` (the namespace and a real PDF written through it).

*Template: [30-automated-report-engine.md](30-automated-report-engine.md)*

## 31 · Model registry and inference API

**What it answers.** The model registry and the inference API.

A model that can say what it is before it is trusted with a number: `pp.zoo` holds published models whose weights are digest-checked on load, and every stored artifact carries a seven-section card — architecture, weights, preprocessing, schema, training, dataset, validation — filled from the file and from nothing else. Reach for this when a model has to be served rather than re-trained, and when the question is "may I load this file" as much as "what does it predict". The registry is `pp.zoo` (`pinneapple_hub.zoo`); the artifact and its card are `pinneapple_core.model_card` and `pinneapple_core.artifact`.

```python
import numpy as np

import pinneapple as pp

print(len(pp.zoo.list()), "models in the registry")
model = pp.zoo.load("airfoil_cst_rans_mlp")             # unpacked and SHA-256 checked, not trusted
print(model.name, model.card.version, model.input_names, "->", model.output_names)

case = model.example()                                  # the first stored reference case
prediction = model.predict(case["inputs"])
print({name: round(float(np.ravel(prediction[name])[0]), 6) for name in model.output_names})
print({name: round(float(value), 6) for name, value in case["reference"].items()})
print(case["trust_decision"], case["query_verdict"])

report = pp.zoo.validate("airfoil_cst_rans_mlp", case["inputs"])
print(report.decisao, round(report.score, 3), len(report.checks), "checks")
```

```python
import tempfile
from pathlib import Path

import torch

from pinneapple_core.artifact import Artifact, load, save
from pinneapple_core.model_card import SECTIONS, UnsafeRebuild, check, missing, require_rebuildable

folder = Path(tempfile.mkdtemp())
model = torch.nn.Linear(2, 3)
path = save(Artifact.from_model(model, init_kwargs={"in_features": 2, "out_features": 3}), folder / "m.ppx")

artifact = load(path)
card = artifact.card()
print(card.verdict(), missing(card))
print(card.weights["tensors"], card.weights["parameters"])

verdict = check(card)
print(verdict["missing"])
print(verdict["why"]["validation"])

rebuilt = artifact.build_model()                        # rebuilt only from modules the policy allows
print(type(rebuilt).__name__, rebuilt.training)
try:
    require_rebuildable("os", "system")
except UnsafeRebuild as refused:
    print(type(refused).__name__, "-", "os:system" in str(refused))
print(len(SECTIONS))
```

**What to expect.** `14 models in the registry`, then `airfoil_cst_rans_mlp 1.0.0 ['T0', 'T1', 'T2', 'M0', 'M1', 'M2', 'alpha_deg'] -> ['Cl', 'Cd', 'Cm']`, the prediction beside the stored reference (`{'Cl': 0.316984, 'Cd': 0.010137, 'Cm': -0.042694}` against `{'Cl': 0.317408, 'Cd': 0.010119, 'Cm': -0.042684}`), `APPROVED pass`, and `APPROVED 1.0 11 checks` — the trust report reproduces the card's metrics on the stored reference and adds the physics checks, so the prediction is not the only evidence.

**Where it lives**

- `pinneapple_core/model_card.py` — `SECTIONS`, `ModelCard`, `card_from_artifact`, `missing`, `check` (with the reason each gap matters), `REBUILD_PACKAGES`, `rebuildable`, `require_rebuildable`, `UnsafeRebuild`.
- `pinneapple_core/artifact.py` — `Artifact` (`.card()`, `.build_model(allow=...)`), `save`, `load`, `IntegrityError`.
- `pinneapple_hub/zoo/` — `list`, `info`, `load`, `status`, `validate`; the weights and the card are bundled and verified against their recorded digests.
- `pinneapple_analysis/trust/` — `TrustReport`, the object `pp.zoo.validate` returns.
- Tests: `tests/test_model_card.py` (the seven sections, the three refusal layers).

*Template: [31-model-registry-and-inference-api.md](31-model-registry-and-inference-api.md)*

## 32 · PINNeAPPle Studio integration

**What it answers.** PINNeAPPle Studio consuming the library without reimplementing anything.

A pipeline you edit in code and run without a notebook, plus the measurement that the Studio's apps are doors onto the library rather than second copies of it. The editing verbs live on `pinneapple_flow.schema.Flow` — `add_node`, `connect`, `disconnect`, `remove_node`, `set_params`, `check` — and each either leaves the document valid or raises with the reason, so an edit cannot produce a flow that only fails at run time. The duplication audit is `pinneapple_studio.duplication`.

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

```python
import json

from pinneapple_studio import duplication

audits = duplication.audit_apps()                    # parses every app and fingerprints the library
print(json.dumps(duplication.summary(audits), indent=1))
print(duplication.problems(audits))
```

**What to expect.** `['geo', 'mesh'] []` for the document and its issues, then `done {'geo': 'done', 'mesh': 'done'}` from a headless run, and `{'x': 65} {'x': [-1.0, 1.0]}` — the `n=65` set after the flow was built is the mesh the engine produced, which is the evidence that the edit reached the run and not only the JSON.

**Where it lives**

- `pinneapple_flow/schema.py` — `Flow` with the six editing verbs, `check`, `save`/`load`, `validate_flow`, `FlowError` (which carries the issues, not only a message).
- `pinneapple_flow/runtime.py` — `run(path, workdir=...)`, the headless engine and the artifacts it returns.
- `pinneapple_studio/duplication.py` — `audit_apps`, `summary`, `problems`, `markdown`, `fingerprint`; the gate is `python -m pinneapple_studio duplication` and the table is `docs/studio/DUPLICATION.md`.
- `pinneapple_studio/` — `catalog`, `search`, `gallery`, `runner`, `api.router`: the Studio's server side.
- Tests: `tests/test_flow_editor.py` (15), `tests/test_studio_duplication.py` (the audit's own detection, proven on a synthetic apps/ tree).

*Template: [32-pinneapple-studio-integration.md](32-pinneapple-studio-integration.md)*

## 33 · Multiphysics coupling engine

**What it answers.** Multiphysics coupling: ports, components and the system that closes them.

The two things a coupled run has to be able to say: what left one side arrived at the other, and whether the seam stopped moving before the loop stopped. `transfer_1d`/`transfer_2d` move a field by overlap rather than by interpolation, so the integral is preserved exactly on two discretisations that are not refinements of each other; `coupling.convergence()` reports one shape for all three strategies — one-way, Gauss-Seidel and monolithic — with the interface residual and the measured contraction rate. The modules are `pinneapple_simulation.multiphysics.transfer` and `.coupling`; `pp.multiphysics` is the door onto the wider package.

```python
import numpy as np

from pinneapple_simulation.multiphysics.transfer import check, transfer_1d, transfer_2d

source = np.linspace(0.0, 1.0, 5)                       # 4 cells
target = np.array([0.0, 0.1, 0.25, 0.3, 0.5, 0.55, 0.8, 0.9, 1.0])   # 8 cells, no shared interior boundary
values = np.array([1.0, 2.0, 3.0, 4.0])

moved = transfer_1d(source, target, values)
print(np.round(moved.values, 3), moved.covered, moved.uncovered)

report = check(source, target, values)
print(report["integral_before"], report["integral_after"], report["conservation_error"],
      f"{report['constant_error']:.1e}")
print(round(report["linear_l1"], 5))

errors = [check(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, 3 * n + 1), np.full(n, 1.0))["linear_l1"]
          for n in (4, 8, 16, 32)]
print([round(float(np.log2(errors[i] / errors[i + 1])), 2) for i in range(3)])

sx, sy = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 4)
tx, ty = np.array([0.0, 0.3, 0.45, 0.7, 1.0]), np.array([0.0, 0.25, 0.6, 1.0])
area = np.arange(1.0, 13.0).reshape(3, 4)
before = float(np.sum(np.outer(np.diff(sy), np.diff(sx)) * area))
after = float(np.sum(np.outer(np.diff(ty), np.diff(tx)) * transfer_2d(sx, sy, tx, ty, area).values))
print(round(before, 6), round(after, 6))
```

```python
import numpy as np

from pinneapple_simulation.multiphysics.coupling import (
    CouplingNotConverged,
    Participant,
    convergence,
    gauss_seidel,
    one_way,
    require_converged,
)

fluid = Participant("fluid", "y", "x",
                    solve=lambda y: 1.0 + 0.5 * np.asarray(y, float),
                    residual=lambda s, y: np.asarray(s, float) - 1.0 - 0.5 * np.asarray(y, float),
                    output=lambda s: np.asarray(s, float))
solid = Participant("solid", "x", "y",
                    solve=lambda x: 0.5 * np.asarray(x, float),
                    residual=lambda s, x: np.asarray(s, float) - 0.5 * np.asarray(x, float),
                    output=lambda s: np.asarray(s, float))

steady = convergence(gauss_seidel(fluid, solid, np.array([0.0]), aitken=False, omega=0.5, tol=1e-10))
print(steady["strategy"], steady["iterations"], steady["converged"], steady["contraction"],
      steady["interface_residual"] <= 1e-10, f"{steady['rate']:.1e}")

loose = convergence(one_way(fluid, solid, np.array([2.0])))
print(loose["strategy"], loose["iterations"], loose["contraction"], loose["interface_residual"])

stalled = gauss_seidel(fluid, solid, np.array([0.0]), aitken=False, omega=0.0, tol=1e-12, max_iter=3)
try:
    require_converged(stalled)
except CouplingNotConverged as refused:
    print(type(refused).__name__, "-", "interface residual" in str(refused))
```

**What to expect.** The field arriving as `[1. 1. 2. 2. 3. 3.2 4. 4.]` with `1.0 0.0` covered, then `2.5 2.5 0.0 4.4e-16` — the integral before and after are the same number, a constant field arrives as the same constant to round-off, and the conservation costs first order: `0.05625`, then `[1.0, 1.0, 1.0]` over 4/8/16/32 cells, which is the honest price measured rather than promised. The 2-D interface conserves its area integral too: `6.5 6.5`.

**Where it lives**

- `pinneapple_simulation/multiphysics/transfer.py` — `transfer_1d`, `transfer_2d`, `check` (conservation, constant preservation, first-order accuracy, uncovered measure); the transfer is overlap-based, which is what makes the integral exact on a non-matching interface.
- `pinneapple_simulation/multiphysics/coupling.py` — `Participant`, `one_way`, `gauss_seidel`, `monolithic`, `convergence`, `require_converged`, `CouplingNotConverged`.
- `pinneapple_simulation/multiphysics/` — `Coupling`, `CoupledCase`, `COUPLINGS`, `CASES` (also exported as `pp.multiphysics`), and `pinneapple_systems.cosimulation` for the graph and engine.
- Tests: `tests/test_interface_transfer.py` (the four transfer measures and the three coupling reports).

*Template: [33-multiphysics-coupling-engine.md](33-multiphysics-coupling-engine.md)*

## 34 · Engineering knowledge engine

**What it answers.** The engineering knowledge engine: what the library knows about the case.

Two namespaces over the reference knowledge a model needs before it needs a solver: `pp.materials` (`pinneapple_data.materials`) hands out a property with its unit, the handbook it was read from and the range over which that handbook states it, and refuses a property nobody sourced instead of returning a plausible float; `pp.equations` (`pinneapple_physics.symbolic_pde`) turns an equation written as SymPy into a residual a network can be trained against. Reach for this when a number is about to enter a model and you need to be able to say where the number came from.

```python
import sympy as sp
import torch

import pinneapple as pp

steel = pp.materials.get("304")                         # the alias resolves to AISI 304
k = steel["k"]
print(k.value, k.unit, "|", k.source, "|", k.validity, k.condition)
try:
    steel["yield_strength"]
except pp.materials.UnsourcedProperty as exc:
    print("refused:", exc)
print(pp.materials.list_materials())

x, y = sp.symbols("x y")
u = sp.Function("u")
laplace = k.value * (u(x, y).diff(x, 2) + u(x, y).diff(y, 2))    # conductivity times the Laplacian
pde = pp.equations.pde_from_sympy(laplace, [x, y], [u])
model = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
residual = pde.to_residual_fn(model)(torch.rand(16, 2, requires_grad=True))
print("residual:", tuple(residual.shape))
print(pde.expr)
```

**What to expect.** `16.2 W/(m K) | ASM Handbook Vol. 2, stainless steels (nominal, 20 degC) | (20.0, 20.0) degC` — value, unit, citation and the condition the value holds at, in one object. Then the refusal, which names what the material does have rather than only what it lacks: `"AISI 304 has no sourced 'yield_strength': it has ['E', 'cp', 'density', 'k', 'nu']"`. `list_materials()` is four rows — `AISI 304`, `Al 6061-T6`, `carbon steel A36`, `water` — on purpose; it replaces the small tables the closed-form modules each carried (`docs/program/DUPLICATION.md` #4), it is not a material database. The values are nominal handbook figures at the stated condition, not certified properties: a design that leans on the last digit needs the mill certificate.

**Where it lives**

- `pinneapple_data/materials.py` — `Sourced` (value, unit, source, validity, condition), `MaterialRecord`, `LIBRARY`, `get`, `list_materials`, `UnsourcedProperty`.
- `pinneapple_core/ontology.py` — `Material`, `Parameter`, `ConstitutiveLaw`: the ontology that already refused a property without a unit.
- `pinneapple_physics/symbolic_pde/compiler.py` — `SymbolicPDE`, `pde_from_sympy`, `to_residual_fn`, `auto_residual`; `symbolic_pde/text.py` — `parse_system`, `EquationSyntaxError`.
- `pinneapple/materials.py`, `pinneapple/equations.py` — the facades, resolving lazily.
- Tests: `tests/test_materials_library.py` (8), `tests/test_gradient_backend_consistency.py`, `tests/test_flow_equations.py`, `tests/test_namespace_facades.py`.

*Template: [34-engineering-knowledge-engine.md](34-engineering-knowledge-engine.md)*

## 35 · Design space exploration

**What it answers.** Design-space exploration.

One study object carries the four things a design decision needs: the design of experiments, the Sobol' indices of each output, the Pareto front, and a feasibility label on every front member. It comes from `pinneapple_analysis.design_study` and is run by `run_study(spec, evaluator)`. Reach for it when the question is "what should I change, what does the answer depend on, and which of these designs am I allowed to build".

```python
from pinneapple_analysis.design_study import run_study
from pinneapple_analysis.design_study.examples import wing_study, wing_vlm

study = wing_study()
run = run_study(study, wing_vlm)                    # the evaluator is the wing model, not a solver: every number
print(sorted({row["tag"] for row in run.rows}))     # is a measurement of that model
print("sensitivity:", run.sensitivity["source"], run.sensitivity["n_evals"])
for output, data in run.sensitivity["outputs"].items():
    print(" ", output, [round(float(index), 3) for index in data["ST"]], data["ranking"])

front = run.pareto[0]
print({key: front[key] for key in ("source", "verified", "feasible", "violated")})
again = wing_vlm({**front["params"], **study.base.fixed, "alpha_deg": 5.0})
print("reproduces:", again == front["outputs"])
print(run.summary()["evaluations"], run.summary()["n_pareto"], len(run.rejected))
```

**What to expect.** `['baseline', 'doe', 'verification']` — the baseline, the DOE and the round that spent the budget on front members. The sensitivity reads `surrogate 1024` and, per output, the total-order index per variable with the ranking: `cd [0.971, 0.028] ['aspect_ratio', 'taper_ratio']` — the indices are computed on the fitted surrogate and the record says `source='surrogate'`, because an index of a model is a statement about that model, not about the physics. Each front member says `{'source': 'solver', 'verified': True, 'feasible': True, 'violated': []}`: the front was re-evaluated on the reference evaluator, and the member is labelled `feasible` / `violated` / `checked` against the limits, with a violating member also listed in `rejected` and the rule it broke. `reproduces: True` is the check that the recorded outputs are what the evaluator says now. `summary()["evaluations"]` prints the budget as spent: `{'used': 14, 'baseline': 1, 'doe': 10, 'verify': 3, 'search': 6, 'max': 20}`, then `8` front members and `8` rejections.

**Where it lives**

- `pinneapple_analysis/design_study/spec.py` — `DesignStudy` (schema `pinneapple-design-study/v1`), `Variable`, `Evaluator`, `Objective`, `Limit`, `Budget`, `Verifier`, and the refusals (an output with no unit, a limit that bounds nothing, an unknown field).
- `pinneapple_analysis/design_study/study.py` — `run_study`, `StudyRun`, `_classify` (feasibility), `_sensitivity` (Sobol' on the surrogate, `NaN` rather than `0.0` where variance is absent).
- `pinneapple_analysis/design_study/examples.py` — `wing_study`/`wing_vlm`, `heatsink_study`/`heatsink_model`, `polar_study` (surrogate), `beam_study`/`beam_fdm` (solver), `slab_study` (pinn).
- Tests: `tests/test_design_space_exploration.py` (28), `tests/test_design_study_workflow.py`.

*Template: [35-design-space-exploration.md](35-design-space-exploration.md)*

## 36 · Active learning and multi-fidelity

**What it answers.** Active learning and multifidelity.

`pinneapple_data.adaptive_sampling` decides where the next evaluation is worth spending: four acquisitions by name (`uncertainty`, `error`, `residual`, `diversity`), a budget, and a stopping rule measured on the surrogate's own uncertainty. The held-out set is passed in and removed from every pool, so the loop cannot spend an evaluation on the data it will later be measured against. Reach for it when each evaluation costs a solver run and you have more designs than budget.

```python
import numpy as np

from pinneapple_data.adaptive_sampling import ACQUISITIONS, REQUIRES, Stopping, adapt

SPACE = {"a": (0.0, 1.0), "b": (0.0, 1.0)}
held_out = np.array([[0.5, 0.5], [0.25, 0.75], [0.75, 0.25]])
seen = []


def response(X):                                   # the expensive thing: an analytic stand-in here
    X = np.atleast_2d(np.asarray(X, float))
    return np.sin(3.0 * X[:, 0]) * np.exp(-X[:, 1])


def counted(X):
    seen.append(np.atleast_2d(np.asarray(X, float)))
    return response(X)


design = adapt(counted, SPACE, budget=64, n_initial=8, batch=4, signals=("uncertainty",), seed=1,
               stopping=Stopping(patience=1, min_gain=0.5), protect=held_out)
print(ACQUISITIONS)
print(REQUIRES["residual"])
print(design.n_evals, design.signals, len(design.rounds), design.stop["reason"])
evaluated = np.vstack(seen)
print("evaluated held-out:", any(np.all(np.isclose(evaluated, point), axis=1).any() for point in held_out))

try:
    adapt(counted, SPACE, budget=16, n_initial=6, batch=5, signals=("residual",), seed=0)
except ValueError as exc:
    print("refused:", exc)
```

**What to expect.** The four names, then what `residual` needs before it can score anything: `a residual callable, passed as signals={'residual': fn}`. `20 ['uncertainty'] 4 no_gain` reads as: twenty evaluations spent of the sixty-four allowed, one signal, four rounds, and the loop stopped on the rule rather than on the budget — the rule watches the surrogate's mean predictive standard deviation over the pool, and `design.stop` keeps the round it stopped on, the value and the limit it was compared with (`reason='budget'` with `stop is False` when the budget is what ended it). `evaluated held-out: False` is the property the phase is about: none of the three protected points was ever handed to the evaluator. The last line is the refusal that keeps the acquisition honest: `the 'residual' acquisition needs a residual callable: theirs is the only one that knows the equation, so pass signals=[{'residual': fn}] (see REQUIRES)`.

**Where it lives**

- `pinneapple_data/adaptive_sampling.py` — `ACQUISITIONS`, `REQUIRES`, `Stopping`, `adapt`, the design record (`X`, `y`, `rounds`, `signals`, `stop`, `stopping`, `report()`), `protect=` for the held-out set.
- Tests: `tests/test_active_learning.py` (33) — budget spent exactly, stopping before the budget, the four acquisitions disagreeing about where to look, and `test_the_held_out_set_is_never_evaluated`.
- Related: `pinneapple_analysis` carries the multi-fidelity side and `pinneapple_autolab.choose_next` the cost-aware acquisition.

*Template: [36-active-learning-and-multi-fidelity.md](36-active-learning-and-multi-fidelity.md)*

## 37 · Workflow orchestration

**What it answers.** Workflow orchestration.

`pinneapple_core.workflows` runs a graph of steps with typed output ports, a content-hash cache, per-attempt directories, retry, cancellation, and a record that is enough to rebuild the workflow and replay it. The five properties are not features alongside each other: a step's identity is the hash of its definition and its inputs, so "the same workflow" is a measurable claim rather than a naming convention.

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

**What to expect.** `{'mesh': 'done', 'solve': 'done'} {'mesh': 'skipped', 'solve': 'skipped'}` — the second run reuses the first by content hash, and the reuse is recorded (`reused_from` on the step, a `step.finished` event carrying it). `same graph: True` because the definition stored in the run record and the submitted one hash the same; `runner.workflow(run_id)` is that record read back, which is what makes a run reproducible from an id. The step's outputs come back as `{'drop': 145.1, 'dry_run': False}`.

**Where it lives**

- `pinneapple_core/workflows/dag.py` — `Step` (`produces`, `needs`, `inputs`, `retries`, `group`), `Workflow` (validation, topological `order()`), `TYPES`, `check_outputs`, `workflow_from_cases`.
- `pinneapple_core/workflows/engine.py` — `WorkflowRunner` (cache, resume, cancellation, `step_hash`, `steps`, `events_of`, `workflow`, `log`), `_remote_refusal`.
- `pinneapple_core/workflows/events.py` — `dag_hash`, the structured event stream; `executors.py` (local/docker/ slurm); `adapters.py` (command/python/openfoam/calculix).
- Tests: `tests/test_workflow_orchestration.py` (17), `tests/test_workflow_events.py`, `tests/test_workflow_remote_executors.py`.

*Template: [37-workflow-orchestration.md](37-workflow-orchestration.md)*

## 38 · Distributed computing

**What it answers.** Distributed compute: local, shell and ssh targets, with availability measured before use.

`pp.compute` (`pinneapple_tools.remote`) answers one question — which machine a job runs on — and answers it by measuring first: `local`, `shell`, `ssh://host`, each with a probe and a reason, and `Compute.select` raises on an unavailable target instead of quietly running somewhere else. Separately, `pp.compute.get_backend`/`set_backend` pick the array engine (PyTorch, JAX, Warp); choosing a machine says nothing about the engine inside the job.

```python
import os

import pinneapple as pp
from pinneapple_tools.remote import worker_report

local = pp.compute.Compute.select("local")
print(local.run(worker_report)["pid"] == os.getpid(), "|", local.describe()["reason"])

try:
    pp.compute.Compute.select("ssh://127.0.0.1", connect_timeout=2)
except pp.compute.BackendUnavailable as exc:
    print("refused:", exc)
```

```python
import os

import pinneapple as pp
from pinneapple_tools.remote import worker_report

# a shell job pays an interpreter import before it does any work, so the wall-clock limit is set for that, not for
# the job: at 5 s the two runs below are stopped mid-import on a loaded machine, which is the next paragraph's lesson
shell = pp.compute.Compute.select("shell", limits=pp.compute.Limits(wall_seconds=180.0))
report = shell.run_many(worker_report, [(0.0,), (0.0,)])
print(report["items"], report["errors"], all(row["pid"] != os.getpid() for row in report["results"]))
print(shell.describe()["enforces"])

tight = pp.compute.Compute.select("shell", limits=pp.compute.Limits(wall_seconds=0.5))
try:
    tight.run(worker_report, 5.0)
except pp.compute.RemoteError as exc:
    print("stopped:", str(exc).splitlines()[0])
```

**What to expect.** `True | the calling interpreter` — on `local` the job is a call in this process. The second half needs no ssh server to be worth reading: it is the refusal this machine actually measures, `ssh://127.0.0.1 is not available: ssh to 127.0.0.1 failed (ssh: connect to host 127.0.0.1 port 22: Connection refused). Nothing was submitted and nothing was moved to another target …`. On a machine with Remote Login on, the same probe answers `True` and the job runs across the hop.

**Where it lives**

- `pinneapple_tools/remote.py` — `Target` (`local`|`shell`|`ssh://[user@]host`, `probe`, `require`, `parse`), `Compute` (`select`, `run`, `run_many`, `describe`), `Limits.enforced_by`, `probe_all`, `worker_report`, `BackendUnavailable`, `JobRefused`, `RemoteError`.
- `pinneapple/compute.py` — the namespace, plus the array-engine switch (`get_backend`, `set_backend`).
- `pinneapple_core/distributed` — spreading items over local processes, which is a different tool from this one.
- Tests: `tests/test_remote_compute.py` (21), `tests/test_namespace_facades.py` (`test_the_compute_namespace_does_not_pretend_a_backend_is_installed`).

*Template: [38-distributed-computing.md](38-distributed-computing.md)*

## 39 · Continual learning and model lifecycle

**What it answers.** Continual learning and the model lifecycle.

Two questions, one module (`pinneapple_core.model_lifecycle`): has the model lost something it used to know, and has a replacement earned the approval it is asking for. The first is arithmetic on the evaluation matrix — accuracy, forgetting and backward transfer, with unmeasured cells skipped rather than read as zero. The second is a policy about evidence: a candidate brings its own validation, dated newer than the approval it would replace, on every trusted task, with each metric improving in its declared direction.

```python
import numpy as np

from pinneapple_core.model_card import ModelCard
from pinneapple_core.model_lifecycle import Version, continual, forgot, replacement

# R[i][j]: the score on task j after training through task i; NaN is a task nobody evaluated
matrix = np.array([[0.90, np.nan, np.nan],
                   [0.80, 0.70, np.nan],
                   [0.60, 0.75, 0.50]])
report = continual(matrix)
print({key: report[key] for key in ("accuracy", "forgetting", "backward_transfer", "n_evaluated")})
print("lost:", forgot(matrix))

approved = Version(name="surrogate-v1",
                   card=ModelCard(validation={"decision": "APPROVED", "at": "2026-01-01T00:00:00+00:00"}),
                   metrics={"rmse": 0.10, "r2": 0.90}, senses={"rmse": "min", "r2": "max"})
better = Version(name="surrogate-v2",
                 card=ModelCard(validation={"decision": "APPROVED", "at": "2026-02-01T00:00:00+00:00"}),
                 metrics={"rmse": 0.08, "r2": 0.93})
print("promote:", replacement(approved, better))

worse = Version(name="surrogate-v3",
                card=ModelCard(validation={"decision": "APPROVED", "at": "2026-03-01T00:00:00+00:00"}),
                metrics={"rmse": 0.12})
print("refused:", replacement(approved, worse))
```

**What to expect.** `{'accuracy': 0.6166…, 'forgetting': 0.125, 'backward_transfer': -0.125, 'n_evaluated': 6}` — the three measures are the arithmetic of the file: task 0 went 0.9 → 0.6, task 1 gained 0.05, and the mean of the signed losses is 0.125. `lost: [0]` names the task that lost, worst first; a one-point wobble stops counting as a loss when the caller passes a `tolerance`. The two `NaN` cells are counted as *not evaluated*, never as zeros — reading a blank as zero would report a catastrophic forgetting that never happened.

**Where it lives**

- `pinneapple_core/model_lifecycle.py` — `Version`, `continual`, `forgot`, `replacement`, `require_replacement`, `MEASURES`, `ReplacementRefused`, `LifecycleError`.
- `pinneapple_core/model_card.py` — `ModelCard` and its `validation` block (decision, date, tasks), which is what the policy reads.
- `pinneapple_analysis/uncertainty/drift/` — `assess_drift`, `DriftThresholds`.
- Tests: `tests/test_model_lifecycle.py` (21), `tests/test_twin_lifecycle.py`.

*Template: [39-continual-learning-and-model-lifecycle.md](39-continual-learning-and-model-lifecycle.md)*

## 40 · Deployment and serving

**What it answers.** Serving: the input schema, a wrong unit refused, and the four answers of a boundary.

Two halves that are not the same step. `pp.deploy.export_onnx` / `export_torchscript` (`pinneapple_tools.model_export`) take a validated model out of the library as a file something else can serve. The boundary in `pinneapple_tools.serving` takes a *request*: it checks the fields, their units and their declared ranges, then the applicability envelope, and returns one of four outcomes — `answered`, `fallback` to the physical solver, `abstained`, `rejected`. A bad request is rejected; a hard question is abstained from; the two are never collapsed into one error.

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

```python
import tempfile
from pathlib import Path

import torch

import pinneapple as pp

folder = Path(tempfile.mkdtemp())
head = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
onnx = Path(pp.deploy.export_onnx(head, str(folder / "head.onnx"), torch.zeros(1, 2)))
scripted = Path(pp.deploy.export_torchscript(head, str(folder / "head.pt"), torch.zeros(1, 2)))
print(onnx.suffix, onnx.stat().st_size > 0, scripted.suffix, scripted.stat().st_size > 0)
print(pp.deploy.OUTCOMES)
```

**What to expect.** One line per request: `answered model 4.0 []`, `fallback solver 1.0 []`, then two refusals that never reached the model — `rejected None ['\'length\' is 20 (m) and the model accepts [0.1, 10] m']` and `rejected None ['\'length\' is given in \'mm\' and the model takes \'m\': convert it before sending, this boundary does not guess a conversion']`. A wrong unit is refused, never converted quietly. The audit trail carries one line per fallback and per refusal, naming the case and the action (`solver`, for the fallback above). Then the fourth outcome, with no solver attached: `abstained 0.5342 None` — the request is a good request, the model simply has no business answering it, so it carries no number (the `distance` says how far outside it is, and the `reason` names the case). An abstention cannot carry a number — `Answer(outcome="abstained", value=1.0)` raises — so "I do not know" has no number-shaped rendering.

**Where it lives**

- `pinneapple_tools/serving.py` — `Field`, `InputSchema.validate`/`vector`, `ServingBoundary.predict`/`predict_many`/ `describe`, `Answer`, `OUTCOMES`.
- `pinneapple_analysis/uncertainty/prediction.py` (`GuardedPredictor`) and `pinneapple_analysis/uncertainty/applicability.py` (`ApplicabilityDomain.fit`) — the envelope that decides `fallback`/`abstained`.
- `pinneapple_tools/model_export/` — `export_onnx`, `export_torchscript`; `pinneapple/deploy.py` — the namespace.
- Tests: `tests/test_serving_boundary.py` (22), `tests/test_namespace_facades.py` (`test_the_exporters_are_the_model_export_ones`).

*Template: [40-deployment-and-serving.md](40-deployment-and-serving.md)*

## 41 · Engineering asset registry

**What it answers.** The engineering asset registry.

`pinneapple_core.artifact` is one container (`.ppx`) for every object a study is made of — solution, model, geometry, mesh, problem, dataset, twin, report — with a manifest, a sha256 per member, provenance and migrations; `artifact_index` addresses those files by content instead of by filename. Reach for it when a result has to be found again, checked against what it claims, and traced to what it was built from.

```python
import hashlib
import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np

import pinneapple as pp
from pinneapple_core.artifact import Artifact, IntegrityError, save
from pinneapple_core.artifact_index import dependencies, digest, graph, index, verify
from pinneapple_core.mesh import Mesh

root = Path(tempfile.mkdtemp())
points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
mesh = save(Artifact.from_mesh(Mesh(points, np.array([[0, 1, 2]])), title="tri"), root / "mesh.ppx")
solution = pp.solve(pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01 / np.pi), "analytic")
study = pp.Artifact.from_solution(solution, title="burgers", units={"u": "1"}, samples=5, seed=0)
save(study, root / "burgers.ppx")

entries = index(root)
print(len(entries) - 1, "by address,", len(entries["__unlinked__"]), "unlinked")
print(digest(mesh) == hashlib.sha256(mesh.read_bytes()).hexdigest())
print(dependencies(study))
print("edges:", graph(root), "| verified:", len(verify(root)["verified"]))

altered = root / "altered.ppx"                       # rewrite one member, keep the manifest exactly as it was
with zipfile.ZipFile(mesh) as source, zipfile.ZipFile(altered, "w") as target:
    for item in source.infolist():
        data = source.read(item.filename)
        if item.filename.endswith("points.npy"):
            buffer = io.BytesIO()
            np.save(buffer, np.load(io.BytesIO(data)) * 2.0)
            data = buffer.getvalue()
        target.writestr(item, data)
altered.replace(mesh)
try:
    pp.load(mesh)
except IntegrityError as exc:
    print("refused:", str(exc).split(";")[0])
print("verify now:", verify(root)["failures"][0]["error"].split(":")[0])
```

**What to expect.** `2 by address, 1 unlinked` — both `.ppx` files keyed by the sha256 of the file, and the one whose manifest names no input reported as unlinked rather than guessed into an edge. `True` is `digest` being the sha256 of the bytes. `dependencies(study)` reads the manifest's stated provenance, not a reconstruction: `[{'kind': 'problem', 'id': 'burgers_1d_default', 'sha256': ''}]` — a `(kind, id, sha256)` triple. `edges: [] | verified: 2` — no edge, because a problem is not an artifact and an edge from it would be invented, and both artifacts loaded and matched their manifests.

**Where it lives**

- `pinneapple_core/artifact.py` — `Artifact`, `KINDS` (eight), `from_geometry`/`from_mesh`/`from_problem`/ `from_dataset`/`from_solution`/`from_twin`/`from_report`, `save`, `load`, `IntegrityError`, `ArtifactError`.
- `pinneapple_core/artifact_index.py` — `digest`, `dependencies`, `index`, `graph`, `verify`.
- `pinneapple_core/registry.py` — the ten kinds the registry knows; `pinneapple_hub`, `pinneapple_lab.manifest` — the hub side and the experiment manifest.
- Tests: `tests/test_artifact_index.py`, `tests/test_artifact_kinds.py` (20), `tests/test_artifact_contracts.py`, `tests/test_artifact_registry.py`.

*Template: [41-engineering-asset-registry.md](41-engineering-asset-registry.md)*

## 42 · Engineering component library

**What it answers.** The engineering component library (pipe, exchanger, pressure profile).

A component is one bundle — geometry, parameters, equations, typed ports, compatible solvers, its solve and its own check — so it can be validated before it is placed in anything, and then compose in a multiphysics `System` through the ports it declares. `pinneapple_systems.process_components.catalog`, exposed on `pp.components`.

```python
import pinneapple as pp
from pinneapple_systems.process_components.catalog import (
    CATALOG, EngineeringComponent, Geometry, get, list_components,
)

print(list_components())
pipe = get("pipe")
described = pipe.describe()
print(described["geometry"]["dimensions"])
print(described["equations"], described["solvers"])
print([(port["name"], port["unit"], port["direction"]) for port in described["ports"]])

evidence = pipe.evidence()                            # the component alone: no system is built to obtain this
print(evidence.ok, {name: round(float(value), 6) for name, value in evidence.checks.items()})
print({name: round(float(value), 4) for name, value in pipe.run(m_dot=1.0).items()})

try:
    EngineeringComponent(name="blank", kind="pipe", geometry=Geometry("cylinder", {"diameter": 0.1}),
                         equations=("Darcy-Weisbach",), ports=pipe.ports, solvers=(), solve=pipe.solve)
except ValueError as exc:
    print("refused:", exc)
```

**What to expect.** `['pipe', 'heat_exchanger', 'control_valve']` — three entries, a demonstration of the bundle rather than the whole process library wrapped. The pipe declares `{'length': 60.0, 'diameter': 0.1, 'roughness': 4.5e-05}`, its equations (`Darcy-Weisbach`, `Colebrook-White`, `continuity`), its solvers, and ports carrying quantity *and* unit: `[('m_dot', 'kg/s', 'in'), ('pressure_drop', 'Pa', 'out'), ('velocity', 'm/s', 'out')]`.

**Where it lives**

- `pinneapple_systems/process_components/catalog.py` — `Geometry`, `EngineeringComponent` (`describe`, `run`, `step`, `port`, `evidence`), `ComponentEvidence`, `CATALOG`, `get`, `list_components`.
- `pinneapple_simulation/multiphysics/components.py` — `Port`, `System`, the protocol a catalogue entry implements.
- `pinneapple_systems/process_components/` — the solvers each entry wraps (`PipeSpec`, `HeatExchangerSpec`, the IEC 60534 valve), and `experimental_validation` for comparing against measurements.
- `pinneapple/components.py` — the namespace.
- Tests: `tests/test_component_catalog.py` (9), `tests/test_process_components.py`, `tests/test_multiphysics_components.py`.

*Template: [42-engineering-component-library.md](42-engineering-component-library.md)*

## 43 · Experimental validation and metrology

**What it answers.** Experimental validation and metrology.

`pinneapple_veriphysics.metrology` makes an experiment an object rather than a column of numbers: an instrument with a range, a resolution and a calibration certificate, a repeatability, and a measurement that carries both. On top of it sits one rule — the *source* of an agreement is decided by the evidence and not by the label — so that a numerical agreement is never reported as experimental validation.

```python
from pinneapple_veriphysics.metrology import (
    Calibration, Evidence, Instrument, Measurement, MislabeledEvidence, Repeatability, classify, compare, record,
    require_experimental,
)

calibration = Calibration(points=[(0.0, 0.2), (50.0, 50.1), (100.0, 100.4)], t=1.0, reference="ITS-90",
                          certificate="CERT-1")
thermocouple = Instrument(name="TC-1", model="K-type", serial="SN1234", range=(0.0, 400.0), unit="degC",
                          resolution=0.1, calibration=calibration)
measured = [Measurement(value, thermocouple, Repeatability(n=5, std=0.08)) for value in (10.0, 20.0, 30.0, 40.0)]

stored = record(measured[0])
print(stored["instrument"]["serial"], stored["instrument"]["calibration"]["certificate"],
      round(stored["corrected"], 4), round(stored["standard_uncertainty"], 5))

evidence = compare([m.corrected + 0.02 for m in measured], measured)   # predictions vs the bench
print(evidence.source, evidence.detail["n"], evidence.detail["within_one_sigma"], evidence.detail["unit"])

print(classify(closed_form=True), classify(other_discretisation=True), classify(measurements=measured))

try:
    require_experimental(Evidence(source="experimental", reference="FEA vs the bench", residual=0.01))
except MislabeledEvidence as exc:
    print("refused:", exc)
try:
    record(99.9)
except TypeError as exc:
    print("refused:", exc)
```

**What to expect.** `SN1234 CERT-1 9.7804 0.03578` — the serial, the certificate, the value corrected by its own calibration, and the standard uncertainty of the mean (s/√n = 0.08/√5 = 0.0358; with no repeatability it is the rectangular half-width of the resolution, 0.1/√12). The comparison against the bench reads `experimental 4 4 degC`: it is experimental *because it carries the instruments*, and all four predictions are inside one sigma. Then the three sources decided from the evidence: `analytical numerical_reference experimental`.

**Where it lives**

- `pinneapple_veriphysics/metrology.py` — `Calibration` (slope, offset, residual scatter, `corrected`), `Repeatability`, `Instrument`, `Measurement`, `record`, `Evidence`, `classify`, `require_experimental`, `compare`, `MislabeledEvidence`, `EXPERIMENTAL`/`NUMERICAL`/`ANALYTICAL`.
- `pinneapple_veriphysics/validation_case.py` — `MeasurementEvidence`, `ReferenceComparison`, where a claim reaches a report; `airfrans` published-value comparison, TEAM problem 7.
- `pinneapple_systems/process_components/experimental_validation.py` — `compare_measurements`, the residual test with no instrument.
- Tests: `tests/test_metrology.py` (11), `tests/test_veriphysics_model_grade.py`.

*Template: [43-experimental-validation-and-metrology.md](43-experimental-validation-and-metrology.md)*

## 44 · Scientific discovery

**What it answers.** Scientific discovery: EDL, SINDy, PDE-FIND and the dimensional test.

Sparse regression over a library of candidate terms — SINDy for a trajectory, PDE-FIND for a field — with the two checks that separate a discovered equation from a curve fit: it is measured on data it never saw, and every surviving term must be able to add up to the target. `pinneapple_analysis.inverse_problems.discovery`, exposed on `pp.discover`.

```python
import numpy as np

import pinneapple as pp

t = np.linspace(0.0, 4.0, 240)
u = 3.0 * np.exp(-1.2 * t)                          # du/dt = -1.2 u, u in m, t in s
du = -1.2 * u
dim = {"m": 1, "s": -1}                             # the dimensions of the contribution each term makes

equation = pp.discover.sindy([pp.discover.Term("u", u, dim)], du, target_dimensions=dim)
print(equation.equation(), round(float(equation.coefficients[0]), 4))
print(equation.n_train, equation.n_holdout, equation.train_residual, equation.holdout_residual)
print(equation.generalises, equation.dimensionally_consistent, [term.name for term in equation.active])

wrong = pp.discover.sindy([pp.discover.Term("u", u, dim), pp.discover.Term("u^2", u ** 2, {"m": 2, "s": -1})],
                          du, target_dimensions=dim)
print(wrong.equation(), wrong.dimensionally_consistent)
print(wrong.dimension_problems[0])
```

**What to expect.** `du/dt = -1.2 u -1.2` — the equation, then the coefficient rounded to four places: recovered to 1e-2. `168 72 1.3989380648373183e-05 7.11731797357444e-07` is the chronological split (the last 30 % is held out by default, because a random split of a trajectory puts a sample's neighbours in the training set) and the two residuals: the equation predicts the part it never saw. `True True ['u']` is `generalises` (holdout ≤ 10 × train), `dimensionally_consistent`, and the term that survived the threshold.

**Where it lives**

- `pinneapple_analysis/inverse_problems/discovery.py` — `Term`, `sindy`, `pde_find`, `dimensional_check`, `equation_string`, `DiscoveredEquation` (`train_residual`, `holdout_residual`, `generalises`, `dimension_problems`, `to_dict`).
- `pinneapple_analysis/inverse_problems/` — the longer workflow beside it: `CandidateLibrary`, `EnsembleKalmanInversion`, `DistillationConfig`, `EquationReport`, `discover_ode`/`discover_pde` (STLSQ path, AICc selection, bootstrap intervals, rollout check).
- `pinneapple/discover.py` — the namespace.
- Tests: `tests/test_scientific_discovery.py` (11), `tests/test_equation_discovery.py` (8), `tests/test_symbolic_distillation.py`.

*Template: [44-scientific-discovery.md](44-scientific-discovery.md)*
