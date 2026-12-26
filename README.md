<div align="center">

<img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/readme/logo-horizontal.png" width="400" alt="PINNeAPPle"/>

### Physics AI that tells you when to trust it

**Solve, simulate, forecast and design with physics-informed AI. Use physics checks and evidence to assess where a model's predictions are reliable.**

[![Tests](https://github.com/PINNeAPPle-Labs/PINNeAPPle/actions/workflows/tests.yml/badge.svg)](https://github.com/PINNeAPPle-Labs/PINNeAPPle/actions/workflows/tests.yml)
[![Physics check](https://github.com/PINNeAPPle-Labs/PINNeAPPle/actions/workflows/physics-check.yml/badge.svg)](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/guides/physics_checks_in_ci.md)
[![PyPI](https://img.shields.io/pypi/v/pinneapple.svg)](https://pypi.org/project/pinneapple/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23343062.svg)](https://doi.org/10.5281/zenodo.23343062)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

</div>

---

## Start here

New to PINNeAPPle? Pick your next step:

| I want to… | Start with |
|---|---|
| Use the library | [Install and solve a first problem](#use-pinneapple) |
| Follow a practical engineering workflow | [10-step guide: drawing to digital twin](docs/program/walkthrough/README.md) · [PDF](docs/program/walkthrough/PINNeAPPle-walkthrough.pdf) · [Download Python scripts](docs/program/walkthrough/PINNeAPPle-walkthrough-code.zip?raw=true) |
| Find runnable examples and API recipes | [13 quickstart recipes](GETTING_STARTED.md) · [Quickstart scripts](examples/quickstart/) · [44 use cases](docs/program/usage/README.md) |
| Train Large Physics Models over a design space (native, SMART-inspired, PhysicsNeMo) | [High-level LPM training](docs/guides/lpm_pipeline.md#train-an-lpm-with-the-high-level-api) |
| Learn interactively | [Colab notebooks](notebooks/colab/README.md) |
| Work with a coding agent | [506 PINNeAPPle Agent Skills](.agents/skills/README.md) · [Skill catalog](.agents/skills/CATALOG.md) · [MCP server](docs/guides/mcp_server.md) |
| Contribute code, docs or examples | [Contributor Hub: find your first issue](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3759) · [Contributor quickstart](#contribute) · [Full issue tracker](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues) · [Meet the contributors](#community-contributors) |

### Use PINNeAPPle

Create a Python environment, install the published library and run a small reference solve:

```bash
python -m pip install pinneapple
python -c "import pinneapple as pp; print(pp.__version__); print(pp.solve('poisson_2d', method='reference').metadata())"
```

No external CFD solver is required for this first example. For the development-only APIs in the new walkthrough,
follow its [installation instructions](docs/program/walkthrough/README.md). The [start-here paths](START_HERE.md)
and [Python quickstart](QUICKSTART.md) explain what to do next.

### Contribute

1. Read the [contribution guide](CONTRIBUTING.md) and choose a scoped task from the [Contributor Hub](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3759); comment on the original issue before starting to avoid duplicate work.
2. Fork the repository and clone **your fork**. Start from the current `main` branch, not a historical branch. From its root, create a focused branch and run:

   ```bash
   git switch -c my-first-contribution
   python -m venv .venv
   source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -e ".[dev]"
   python -m pytest -q tests/test_walkthrough_assets.py tests/test_module_map.py
   ```

3. Make a focused change, add a test, and open a pull request against `main`.

The [module map](docs/architecture/module_map.md) explains the architecture and the
[source directory guide](src/README.md) leads to every package and subpackage. [Tests](tests/README.md), [examples](examples/README.md),
[templates](templates/README.md), [notebooks](notebooks/README.md) and [documentation](docs/) live separately. You do not need to learn all 52 packages to make a first contribution.

<img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/readme/mosaic.jpg" width="100%" alt="Highlights: global weather forecast, OpenFOAM airliner and Ahmed body, physics ensembles, MeshGraphNet, LBM, qualitative preview, PINNs for electrodynamics and heat, design apps"/>

---

## PINNeAPPle 1.2.0 (Beta)

The latest published release is [PINNeAPPle 1.2.0 on PyPI](https://pypi.org/project/pinneapple/1.2.0/) (24 December 2026). PINNeAPPle remains **Beta**. The [API policy](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/api_stability.md) distinguishes a compatibility-managed core from experimental APIs. The version number is not a claim of complete cross-platform or production validation.

Highlights of 1.2.0 (see the [versioned changelog](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/v1.2.0/CHANGELOG.md#120---2026-12-21) for the release scope):

- PhysicsDataBundle for exchanging nodal fields among solvers and surrogate pipelines, with stage-specific evidence checks.
- Additional optional solver, geometry, model and agent integrations; availability depends on external packages and configuration.
- Guarded surrogate workflows, independent reference-grid evaluation, conditional search and frozen-test verification gates.

The 1.0.0 foundational release introduced:

- Install profiles for first studies, CFD, research, and deployment. The [Quickstart](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/GETTING_STARTED.md) has 13 recipes with smoke tests.
- Reproducible numerical preflight protocols: [1D heat conduction](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/benchmarks/1.0.0-preflight-heat1d.md) with a closed-form reference and an independent solver, and a [small CPU Poisson comparison with a reference PINN library](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/benchmarks/1.0.0-preflight-poisson.md). The published measurements were taken on development code, not the released wheel; they are not evidence of a general speed or accuracy advantage.
- An [experimental `PhysicalProblem` study workflow](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/guides/agent_physics_study.md) with seven operations discoverable through MCP and machine-readable evidence.

See the [1.0.0 changelog](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/CHANGELOG.md#100---2026-12-03) and the [migration notes](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/migration/1.0.md). The GitHub `main` branch, gallery and roadmap may include work newer than 1.2.0. Development implementations, research demonstrations and proposed work are not evidence that a capability is available or industrially qualified in the published wheel.

## Statement of need

Physics-informed neural networks, neural operators (DeepONet, FNO), graph networks on meshes and classical solvers each
live in their own library, with their own problem description, and they are usually judged by their error against a
reference solution that does not exist once a model is used on new cases. PINNeAPPle is for researchers and engineers
in computational science who train or compare physics-based surrogate models and need to know when those models stop
being valid. It gives every method one problem description, a comparison interface and a record of each run, and it
checks each prediction against the physics (equation residuals, conservation, bounds and each model's declared
assumptions) without needing a reference. It works next to a reference PINN library and the reference operator framework instead of replacing them:
`pinneapple_physics.deepxde_bridge` trains a problem description with a reference PINN library, and for the reference operator framework there are adapters
for models trained there, but no path from a `pp.PhysicalProblem` to the reference operator framework-Sym solver (what is and is not
integrated, and a CPU benchmark against both: [`examples/vs_physicsnemo`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/vs_physicsnemo/README.md),
[`benchmarks/vs_frameworks/REPORT.md`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/benchmarks/vs_frameworks/REPORT.md)). See
[`paper/paper.md`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/paper/paper.md) for how it relates to other libraries.

## The whole Physics-AI workflow, not only PINNs

Physics-informed neural networks are one tool among several. PINNeAPPle covers the workflow industrial Physics-AI runs on:

| Step | In the library |
|---|---|
| Geometry | CAD and parametric shapes, fit-for-purpose meshes and their quality report (`pinneapple_design`, `pinneapple_data.cae`) |
| Simulation campaigns | OpenFOAM, CalculiX, lattice Boltzmann and spectral solvers, run many times over a design space (`pp.cfd`, the OpenFOAM campaign runner) |
| Surrogates | neural operators (FNO, DeepONet), graph networks (MeshGraphNet), MLPs and reduced-order models trained on those campaigns |
| Physics-informed models | PINNs from symbolic equations (`PINNFactory`), inverse problems, hard constraints |
| Optimisation | design search on top of a surrogate, verified back in the solver |
| Verification | grid convergence, physics audit, applicability domains, evidence records, equal-budget benchmarks (`pp.benchmark`, `pinneapple benchmark run`) |

Which learned method fits which problem is a question of evidence, not of taste: see
[Choosing a method](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/guides/choosing_a_method.md) and the equal-budget benchmark behind it.

## How the library is laid out

PINNeAPPle is a physics computing framework, and a PINN is one method inside it. The code is
organised into seven planes — Physics IR, Data, Compute, AI, Engineering, Validation and
Evidence — and a feature enters the core only if it strengthens one of them or a connection
between two. The public namespaces (`pp.data`, `pp.decision`, `pp.solvers`, `pp.cae`, …) are
being renamed onto that map; the target, the current state and the rules are in
[Public namespace](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/architecture/public_namespace.md), and the admission test is in
[The seven planes](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/architecture/seven_planes.md).

## What makes it different

Most Physics AI libraries stop at the prediction. PINNeAPPle adds a **trust layer**, so a model can say how good it is right now:

- **"This model just left its domain."** Every model's PDE residual on the current case, compared with its level in its own domain, switches the ensemble on the **first** case of a new regime instead of after errors pile up.
- **"Why did it fail?"** Each model declares its physical assumptions (laminar, incompressible, smooth wall...); the physics audit checks them on every case, routes to a model whose physics fits, and attributes failures to a regime change, extrapolation, a numerical problem or missing physics, even when the residual looks fine. See [docs/core_concepts/physics_audit.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/core_concepts/physics_audit.md).
- **"That was the sensor, not the process."** A physics check of the reading itself keeps sensor noise from switching models or teaching them anything.
- **"Trust this forecast for 3.8 days."** Skill by lead time and a useful horizon for every forecast, next to the operational models.
- **"Here is the evidence."** Conservation and boundary-condition checks, uncertainty, provenance and a decision layer that only learns from verified results.

<div align="center">

| | |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/physics_ensemble/sensor_noise_comparison.gif" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/apps/13-aircraft-render-streamlines.jpg" width="100%"/> |
| **Regime change or sensor noise?** Five model families (FNO, GNN, DeepONet, PINN, CNN); with the physics check of the reading (right), noisy readings never switch the model. | **OpenFOAM in the loop.** An airliner designed and optimised in the library, verified with 3D RANS; streamlines coloured by speed. |
| <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/physics_ensemble/five_model_families.gif" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/studio/ahmed-streamlines.jpg" width="100%"/> |
| **Adaptive physics ensembles.** The model chosen on each case against the exact field, as the regime drifts. | **External aerodynamics from any STL.** The Ahmed body, meshed and solved automatically. |
| <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/examples/meshgraphnet/_out/cylinder_flow/rollout.png" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/qualitative/heat_sink_preview.png" width="100%"/> |
| **Neural operators and graph networks.** A MeshGraphNet rollout of the flow past a cylinder against the solver. | **Qualitative preview before any solver.** Which design change should help, by which mechanism, and how sure it is. |
| <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/studio/f1-cp-top.jpg" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/studio/f1-drs-components.png" width="100%"/> |
| **A Formula car in OpenFOAM.** A parametric open-wheel car with wings, floor and diffuser, solved at 70 m/s with a moving road; skin pressure coefficient. | **Forces by component.** Opening the DRS flap cuts the rear-wing drag by 56 %; the wheels give part of it back. A pipeline demonstration, not a validated F1 model. |

</div>

## Physics checks in CI

`pinneapple check` is a linter for physics: it fails a pull request when a simulation result or a Physics-AI model
breaks conservation, its PDE, its boundary or initial conditions, bounds, units, its training range, a stored
reference or the integrity of its files. Zero configuration to start, rule ids with fixes (`PC101`...), exit
codes, SARIF and JUnit; the GitHub Action annotates the line that caused the violation.

```yaml
# .github/workflows/physics-check.yml, in a job with `permissions: security-events: write`
- uses: actions/checkout@v4
- uses: PINNeAPPle-Labs/PINNeAPPle@main    # pin a tag or a commit SHA
```

```bash
pinneapple check cases/ models/            # locally: same rules, readable output, exit code 1 on a violation
```

<div align="center"><img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/physics_check/pr_blocked.gif" width="80%" alt="A pull request blocked because the lid boundary condition of an OpenFOAM cavity changed"/></div>

Rules, configuration and the Action: [docs/guides/physics_checks_in_ci.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/guides/physics_checks_in_ci.md).

## Discovering physical laws from data

The same library that solves equations also finds them. Each discovery is an experiment in the [PINNeAPPle Lab](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/core_concepts/lab.md), with its data, code, checks and figures in the database:

<div align="center">

| | |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/discovery/pendulum_video.gif" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/discovery/kepler.png" width="100%"/> |
| **Law from video, video from the law.** The angle is measured from the frames (left). Weak-form sparse regression finds θ'' = −0.152 θ' − 12.23 sin θ, so g = 9.787 m/s² (0.24 % off). The discovered law is re-rendered (right) and keeps predicting after the camera stops. | **Kepler's third law from real orbits.** Nineteen bodies around the Sun, Jupiter and Saturn (NASA fact sheets) give P ∝ a^1.4999 and the masses of the three centres within 0.1 %. All of them collapse onto P = 2π√(a³/GM). |
| <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/discovery/lorenz.png" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/blackhole/interstellar_frame.png" width="100%"/> |
| **Chaos, AI-Lorenz style.** From noisy, subsampled data, extreme-learning-machine smoothing (the free function of X-TFC) plus sparse selection recovers σ, ρ, β within 2 %. | **Black-hole weather.** A U-Net forecast of the gas around a black hole (Duarte, Nemmen & Navarro 2022), ray-traced through curved spacetime, with the mass check that flags drift without the truth. |

</div>

```bash
python -m pinneapple_lab run pendulum_video          # or kepler_law, lorenz_discovery, ...
python -m pinneapple_lab report --html               # lab/index.html: every run, its checks, its code, its data
python -m pinneapple_lab examples --run              # every example and use case, into the same database
python -m pinneapple_lab serve                       # the catalogue as a web app: files, JSON API, dataset downloads
```

---

## Experiment gallery

Every picture below is a lab run with its checks against a reference. The whole set, with tiers and trust cards, is
in the **[experiment catalogue](https://pinneapple-labs.github.io/PINNeAPPle/lab/)** (`python -m pinneapple_lab site`).

| | |
|---|---|
| ![Stirred tank: 12 000 DEM particles suspended as the impeller speeds up](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/stirred_tank.gif) | ![Cantilever under load, von Mises in post-processor bands](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/cantilever_loading.gif) |
| **Solids suspension in a stirred tank** ([MP4](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/assets/lab/stirred_tank.mp4)): 90 % off the bottom at 288 rpm, inside Zwietering's 237-474 rpm (`particle_suspension`) | **3-D FEA, C3D8I hexahedra**: tip deflection within 0.6 % of Timoshenko, CalculiX on the same mesh within 3e-6 (`solid_fem`) |
| ![L bracket in CalculiX, von Mises](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/bracket_calculix_render.jpg) | ![Bar in torsion, von Mises](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/torsion_von_mises.png) |
| **CalculiX from Python** (`pp.fea`): gmsh C3D10 bracket, bending stress vs M c / I, fillet peak converged (`calculix_case`) | **Square bar in torsion**: twist rate and shear within 1 % of Saint-Venant |
| ![Turbulent flow through a 90 degree bend](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/pipe_bend_streamlines.jpg) | ![Kenics static mixer, concentration on cross-sections](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/kenics_striations.png) |
| **90° pipe bend, k-omega SST**: friction within 3.6 % of Colebrook, Dean vortices (`pipe_flow`) | **Kenics static mixer**: striations double at each element, 6x better mixing than the empty pipe |
| ![Worn bar end coloured by wear depth](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/bar_wear_render.jpg) | ![Running-in of a crowned bar end](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/bar_wear_running_in.gif) |
| **Sliding wear of eight materials**: worn volume = K F s exactly, steady rate vs flat punch (`bar_wear`) | **Running-in**: contact pressure from a Hertz-like peak to a flat punch |
| ![Road car in OpenFOAM](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/car_cfd_beauty.jpg) | ![Black-hole accretion forecast, Interstellar style](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/interstellar_forecast.gif) |
| **Road car, OpenFOAM 3-D**: CD 0.288 (`vehicle_cfd`) | **Black-hole weather**: forecast vs simulation (`repo_results`) |
| ![Parametric ROM errors on unseen designs](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/rom_errors.png) | ![Kenics mixer streamlines](https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/lab/kenics_streamlines.jpg) |
| **Reduced-order models**: POD-GPR of a 3-D FEM beam, 0.4 % median error on unseen designs, 16 000x faster (`rom_study`) | **Static mixer streamlines** through six Kenics elements |

## Install

Python 3.10 or newer. Install the profile that matches your work:

| Profile | Install command | Use it for |
|---|---|---|
| `start` | `python -m pip install 'pinneapple[start]'` | First studies; same dependencies as the base package |
| `cfd` | `python -m pip install 'pinneapple[cfd]'` | CAD, meshing, and 3D viewing |
| `research` | `python -m pip install 'pinneapple[research]'` | PINNs, uncertainty, JAX, and figures |
| `enterprise` | `python -m pip install 'pinneapple[enterprise]'` | Serving, signatures, physics checks, and MCP |

`pinneapple[all]` combines these profiles with additional extras; it does not install every specialist backend or external solver. Install OpenFOAM and CalculiX separately if you need them. Run `pinneapple doctor <profile>` to check your environment. See the [installation guide](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/getting_started/installation.md) for platform notes.

Or start in the browser, on a free Colab GPU (each notebook installs PINNeAPPle in its first cell):

| Notebook | |
|---|---|
| First PINN: heat in a plate, with its physics checks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/01_first_pinn_heat.ipynb) |
| Airfoil: geometry, surrogate prediction, validation against stored CFD | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/02_airfoil_surrogate.ipynb) |
| Equal-budget benchmark of methods | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/03_equal_budget_benchmark.ipynb) |
| Lunar rover terramechanics and its animated dashboard | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/04_lunar_rover_dashboard.ipynb) |
| Verify a model: the trust card catching bad predictions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/05_verify_a_model.ipynb) |
| Joule-Thomson cooling of natural gas across a globe valve: throttling, the valve geometry and an OpenFOAM real-gas CFD run through the library (in Portuguese) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PINNeAPPle-Labs/PINNeAPPle/blob/main/notebooks/colab/07_valvula_joule_thomson.ipynb) |

Working with a coding agent (Gemini CLI, Antigravity, Claude Code, Codex, Cursor)? [`AGENTS.md`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/AGENTS.md) is the
guide it should read, and `pip install "pinneapple[mcp]"` adds an MCP server, `pinneapple-mcp`, with tools to solve,
benchmark and validate ([how to plug it in](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/guides/mcp_server.md)).

## Five things to try

<details open>
<summary><b>1. Solve a PDE and compare against the exact solution</b></summary>

```python
import pinneapple as pp

prob = pp.PhysicalProblem.from_preset("burgers_1d", nu=0.01 / 3.141592653589793)
exact = pp.solve(prob, "analytic")                      # Cole-Hopf closed form
pinn = pp.solve(prob, "pinn", epochs=4000)            # physics-informed network
print(pp.compare(prob, ["pinn"], reference="analytic", options={"pinn": {"epochs": 4000}}))
```
`pp.Experiment(...).run()` records the result with the problem's fingerprint. To add a method of your own, see [the module index](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/org/reference/index.html) (`pinneapple_physics.solving.register_method`).
</details>

<details>
<summary><b>2. An ensemble that notices a regime change on its first case</b></summary>

```python
import numpy as np
from pinneapple_physics.advection_diffusion_1d import AdvectionDiffusion1D
from pinneapple_physics.ensemble import PhysicsEnsemble, from_callable

ad = AdvectionDiffusion1D()                             # u_t + c u_x = nu u_xx, exact solutions
experts = [from_callable("surrogate A (built for nu=0.01)", lambda q: ad.exact({**q, "nu": 0.01})),
           from_callable("surrogate B (built for nu=0.2)", lambda q: ad.exact({**q, "nu": 0.2})),
           from_callable("upwind scheme", lambda q: ad.finite_difference(q, "upwind"))]

rng = np.random.default_rng(0)                          # the diffusivity jumps half way: a regime change
cases = [ad.random_case(rng, nu) for nu in [0.01] * 30 + [0.2] * 30]

def implausible(q):                                     # physics on the reading itself: energy a real state lacks
    e = np.abs(np.fft.rfft(q["u0"])) ** 2
    return e[8:].sum() / e.sum() > 1e-4

ens = PhysicsEnsemble(experts, mode="select",
                      residual_fn=ad.residual, residual_lookahead=2.0,   # switch on the first new case
                      measurement_check=implausible)                     # sensor noise never switches it
run = ens.run(cases, [ad.exact(q) for q in cases])
print(run.switches(), run.summary()["ensemble"])
```
Output: `[(0, 'surrogate A (built for nu=0.01)'), (30, 'surrogate B (built for nu=0.2)')] 0.0`. The switch is at case 30, the first case of the new regime. Without `residual_lookahead` it takes five cases, and the error is 0.0103. See [docs/core_concepts/physics_ensembles.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/docs/core_concepts/physics_ensembles.md).
</details>

<details>
<summary><b>3. Know which design change should help, before simulating</b></summary>

```python
from pinneapple_design.geometry.bodies import box
from pinneapple_design.qualitative import Assembly, preview

def heat_sink(n_fins):                                  # base + fins along the flow (x), metres
    parts = {"base": box((0.08, 0.06, 0.004), (0.04, 0, 0.002))}
    for i in range(n_fins):
        y = -0.03 + 0.00075 + i * (0.06 - 0.0015) / (n_fins - 1)
        parts[f"fin{i}"] = box((0.08, 0.0015, 0.03), (0.04, y, 0.019))
    return Assembly(parts)

p = preview({"8 fins": heat_sink(8), "20 fins": heat_sink(20)}, "maximize heat rejection",
            conditions={"U": 2.0, "dT": 40.0, "base_part": "base"}, lang="en")
print(p.text())                                         # direction, mechanisms, confidence, before any solver
```
Then `p.quantify(...)` runs the accurate physics on the variants worth it and reports where the qualitative reading was right ([examples/qualitative](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/qualitative)).
</details>

<details>
<summary><b>4. A 3D digital twin in the browser</b></summary>

```python
import numpy as np, trimesh
from pinneapple_twin3d import Scene

pipe = trimesh.creation.cylinder(radius=0.05, height=1.0, sections=48)
wear = np.linspace(0, 1, 3)[:, None] * np.abs(pipe.vertices[:, 2])[None, :]     # (time, vertex)
sc = Scene("Pipe wear", times=[0, 1, 2], time_unit="year")
sc.add_trimesh("pipe", pipe, group="line A")
sc.add_field("pipe", "wear_depth", wear, unit="mm")
sc.add_sensor("PT-101", (0.0, 0.06, 0.3), unit="bar", series=[4.1, 4.0, 3.8], envelope=(3.5, 5.0))
sc.export("out/pipe_twin")                                          # scene.json + geometry.glb + fields.bin + web viewer
```
Open `out/pipe_twin/index.html`: geometry, the field over time, sensors with their operating envelopes. USD export for a simulation platform with `usd=True`.
</details>

<details>
<summary><b>5. A global weather forecast, Earth-2 style</b></summary>

```python
from pinneapple_physics.weather.data import download, Era5Store
from pinneapple_physics.weather.train import Forecaster
from pinneapple_physics.weather.viz import earth2_gif

ck = "examples/weather_forecasting/checkpoints/"
store = Era5Store(download("wx/era5", (2021, 2021), normalization=ck + "era5_64x32_normalization.json"))  # public ERA5
fc = Forecaster.load(ck + "phase1_step15000_fp16.pt", store)

i = store.index("2021-06-23T00")                        # five days before the 2021 heat dome
x = store.state[i - 1:i + 1]
f = store.denorm(fc.rollout(x[1], x[0], store.times[i], steps=24)[0])           # 6 days, every 6 h
t = store.denorm(store.state[i:i + 25])
c = store.channels.index("t2m")
earth2_gif("heat_dome.gif", "t2m", t[:, c], f[:, c], store.lat, store.lon, store.times[i:i + 25],
           lead_hours=range(0, 145, 6), horizon={"useful_hours": 91, "no_skill_hours": 96},
           title="Heat dome, June 2021", center=(42, -128))
```
ERA5 comes from the public WeatherBench2 bucket, no account needed. To finish training and score against IFS HRES, Pangu-Weather and NeuralGCM, see [examples/weather_forecasting](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/weather_forecasting).
</details>

---

## Module map

The Python source lives in [`src/`](src/). Install with `pip install -e .` from a checkout; the existing `import pinneapple as pp` and `pinneapple_*` imports are unchanged.

Nine folders, each holding several modules, so the tree says what belongs with what before it says how many
packages there are. The same tree, with the rules behind the grouping, is
[docs/architecture/module_map.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/docs/architecture/module_map.md),
and a test keeps the two copies identical. `pp` advertises 45 names (see
[Public namespace](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/docs/architecture/public_namespace.md));
every namespace below is reachable as `pp.<alias>` and through `pp.advanced.<alias>`, which are the same objects.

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

`pinneapple_models`, `pinneapple_solvers` and `pinneapple_train` are compatibility aliases of the modules above.

The folders are the map, not the disk: the packages still live side by side at the repository root, and
`docs/architecture/package_surface_proposal.md` records why merging them physically is the second step, not the first
— 400-odd import sites depend on the current names.

---

## Use cases you can run

| Area | Example | What it shows |
|---|---|---|
| Weather | [`examples/weather_forecasting`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/weather_forecasting) | Global ERA5 model, skill by lead against IFS/Pangu/NeuralGCM, seven extreme events |
| Ensembles | [`examples/physics_ensemble`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/physics_ensemble) | Five model families, regime detection, sensor noise against regime change |
| Aerodynamics | [`apps/aero_optimizer`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/apps/aero_optimizer), [`examples/use_cases/concorde_high_aoa`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/concorde_high_aoa) | Design optimisation with OpenFOAM verification, high angle of attack |
| Thermal | [`apps/heatsink_sizer`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/apps/heatsink_sizer), [`apps/pcb_hotspot`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/apps/pcb_hotspot), [`examples/use_cases/fin_convection_inverse`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/fin_convection_inverse) | Sizing, hot spots, inverse convection |
| Structures | [`examples/use_cases/solid_mechanics`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/solid_mechanics), [`examples/use_cases/crash_surrogate`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/crash_surrogate), [`examples/calculix_cantilever`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/calculix_cantilever) | FEM surrogates, crash, CalculiX bridge |
| Digital twins | [`examples/use_cases/heated_channel_twin`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/heated_channel_twin), [`examples/use_cases/drill_pipe_surrogate`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/drill_pipe_surrogate) | Live twins, surrogates in the loop |
| Field robotics | [`examples/use_cases/terramechanics`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/terramechanics) | Wheel-soil physics |
| Synthetic data | [`examples/use_cases/physics_data_factory`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/use_cases/physics_data_factory) | Simulation → rendered images for training |
| Design | [`examples/qualitative`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/examples/qualitative) | Qualitative preview, then the quantitative check |

The Engineering Apps in [`apps/`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/apps) (heat-sink sizer, PCB hot spots, mesh quality, simulation preflight and comparator, model lineage, interoperability hub, ...) are FastAPI services with a web front end, built on the library.

**Flow Studio** ([`apps/flow_studio`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/apps/flow_studio/README.md)): describe a problem in words, get proposed node graphs (domain, editable equations, classical solvers, PINNs, neural operators, inverse problems, validation with the Lab seal, digital twin, ...), edit and run them on a canvas, or headless with `python -m pinneapple_flow run flow.json`. `pip install -e ".[flow]"` then `python -m pinneapple_flow studio`.

<div align="center">

| | | |
|:---:|:---:|:---:|
| <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/apps/01-heatsink-sizer.jpg" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/apps/09-mesh-quality.jpg" width="100%"/> | <img src="https://raw.githubusercontent.com/PINNeAPPle-Labs/PINNeAPPle/main/docs/assets/apps/11-model-lineage.jpg" width="100%"/> |
| Heat-sink sizer | Mesh quality | Model lineage |

</div>

---

## Releases

Published 1.x versions on PyPI:

| Version | Scope |
|---|---|
| [1.2.0](https://pypi.org/project/pinneapple/1.2.0/) | Latest release; Beta, expanded data exchange and optional workflows |
| [1.1.1](https://pypi.org/project/pinneapple/1.1.1/) | Beta; packaging and model-card integrity fix |
| [1.1.0](https://pypi.org/project/pinneapple/1.1.0/) | Beta; consolidated library improvements |
| [1.0.2](https://pypi.org/project/pinneapple/1.0.2/) | Beta patch |
| [1.0.1](https://pypi.org/project/pinneapple/1.0.1/) | Beta patch |
| [1.0.0](https://pypi.org/project/pinneapple/1.0.0/) | Initial 1.x Beta release |

Full [PyPI release history](https://pypi.org/project/pinneapple/#history) and [changelog](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/main/CHANGELOG.md). The historical roadmap milestones below are tracking milestones, not necessarily separately published PyPI versions.

| milestone | theme | tracking issue |
|---|---|---|
| **v0.7.0** | Foundations you can trust: one front door, the Experiment record with provenance (PINNeAPPle Lab), benchmark protocol, units, plugins, CI tiers | [#420](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/420) |
| **v0.8.0** | Surrogates with evidence: validation cards, V&V reports, FMU export, measured cost, active learning, multi-fidelity, law discovery, vision | [#421](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/421) |
| **v0.9.0** | Twins and discovery at scale: digital twins with real sensors and OpenUSD, equation discovery in the Experiment flow, reproducibility, weather horizons | [#422](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/422) |
| **v1.0.0 (Beta)** | Compatibility policy for the core, experimental APIs outside it, with install profiles, tested Quickstart recipes, reproducible preflight protocols, and an experimental agent study workflow | [#423](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/423), plan [#1135](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/1135) |

## Roadmap

- **Core** ([#343](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/343)):
  - a trust object attached to every prediction (today: `pp.trust_card`, `pinneapple_analysis.trust`);
  - data assimilation with neural models;
  - adaptive fidelity driven by the trust horizon;
  - "bring your foundation model, PINNeAPPle verifies it";
  - a trust benchmark with a public leaderboard;
  - embedded execution for drones and robots;
  - generic event scoring;
  - sensor placement;
  - evolutionary methods where gradients cannot help (symbolic regression for closures, quality-diversity search for designs and for the cases where models fail).
- **New areas** ([#327](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/327)):
  - satellite nowcasting;
  - robotics and drones;
  - river discharge from video;
  - floods, fire, landslides and tailings dams;
  - methane from space and air quality;
  - batteries;
  - manufacturing drift;
  - structural health;
  - agriculture;
  - oil, gas and CO2 storage;
  - power grids;
  - maritime;
  - additive manufacturing.
- **Law discovery** ([#428](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/428)):
  - from real data: Hubble-Lemaître, gyrochronology, galaxy rotation, exoplanet relations, tides, drag laws;
  - from images and video: smartphone mechanics, vortex streets, jet breakup, crack growth, droplets;
  - the inverse: law to labelled video at scale, and video to parameters with a trust flag.
- **Showcases** ([#344](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/344)):
  - flagships: a hurricane from satellite to street, the drone that knows it is broken, a phone video to river discharge, an aircraft designed in an afternoon, a battle of the models;
  - moonshots from first principles ([#427](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/427)): a Starship-style heat shield, full-flow engines, Mars propellant plants, battery runaway, humanoids, low-pressure tubes, rapid hardware iteration;
  - science fiction with real physics: terraforming Mars, a tidally locked exoplanet, a warp bubble that shows where it breaks physics, a space elevator, a fusion tokamak, weather inside an O'Neill cylinder, flying on Mars and Titan, planetary defence, listening to black holes.

---

## Philosophy

> *If you can't validate it, you shouldn't deploy it.*

Correct formulations, reliable validation, understanding failure modes, and decisions made on evidence.

## Citation

If you use PINNeAPPle in your research, please cite it. [`CITATION.cff`](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/v1.2.0/CITATION.cff) holds the citation metadata
(GitHub shows it under "Cite this repository"). The DOI below identifies the release collection (concept DOI); cite the exact version or version-specific DOI used in your work where available:

```bibtex
@software{pinneapple2026,
  title        = {PINNeAPPle: An Open-Source Physics AI Research and Experimentation Platform},
  author       = {Barros, Yan and Schiassi, Enrico},
  year         = {2026},
  url          = {https://github.com/PINNeAPPle-Labs/PINNeAPPle},
  version      = {1.2.0},
  doi          = {10.5281/zenodo.23343061}
}
```

## Licensing and third-party components

PINNeAPPle Core is **Apache-2.0**. The full policy — including the dependency table, the copyleft decisions and the
provenance rules — is in [`docs/licensing.md`](docs/licensing.md). The short version:

- **No GPL/AGPL code is copied into this repository.** The idea is not copyrightable; the expression is.
- **Gmsh** is a research-only extra. Its Python bindings load `libgmsh` in-process, so commercial deployments use a
  separately installed executable through the out-of-process adapter (`PINNEAPPLE_GMSH_BACKEND=cli`), never the
  bindings. See [`ADR-0001`](docs/adr/ADR-0001-gmsh-license-boundary.md).
- **OpenFOAM and CalculiX** are separate executables invoked through files and subprocesses; no solver code is
  linked into the product.
- **Noether and AB-UPT** are research-only (`ENPL` / `CC-BY-NC-4.0`) and blocked in commercial mode.
- **Execution and distribution are different questions.** GPL permits commercial execution; it constrains the
  distribution of a combined program. The interim policy is in
  [`docs/compliance/INTERIM_LICENSING_POLICY.md`](docs/compliance/INTERIM_LICENSING_POLICY.md), and the per-component
  matrix is emitted in `docs/compliance/remediation.json`.
- Every declared dependency has a recorded licence and every scientific implementation has a provenance record;
  the SPDX 2.3 and CycloneDX 1.5 SBOMs are in [`docs/compliance/sbom/`](docs/compliance/sbom/).

The compliance gate (`make compliance`) checks the records; the policy is not a legal opinion.

## Community contributors

Thank you to the community members who have helped make PINNeAPPle better through code,
documentation, independent tests, thoughtful proposals and reproducible bug reports. Every
contribution matters, including work still under review.

**Contributors with merged pull requests**

<p>
  <a href="https://github.com/Aaqibhafeezkhan" title="Aaqibhafeezkhan"><img src="https://avatars.githubusercontent.com/u/292322256?v=4&amp;s=112" width="56" height="56" alt="Aaqibhafeezkhan's GitHub profile" title="Aaqibhafeezkhan" /></a>
  <a href="https://github.com/Ashutosh-Panda2004" title="Ashutosh-Panda2004"><img src="https://avatars.githubusercontent.com/u/133190480?v=4&amp;s=112" width="56" height="56" alt="Ashutosh-Panda2004's GitHub profile" title="Ashutosh-Panda2004" /></a>
  <a href="https://github.com/Bhavyashah20" title="Bhavyashah20"><img src="https://avatars.githubusercontent.com/u/124488165?v=4&amp;s=112" width="56" height="56" alt="Bhavyashah20's GitHub profile" title="Bhavyashah20" /></a>
  <a href="https://github.com/blazze-dev" title="blazze-dev"><img src="https://avatars.githubusercontent.com/u/297856007?v=4&amp;s=112" width="56" height="56" alt="blazze-dev's GitHub profile" title="blazze-dev" /></a>
  <a href="https://github.com/enezmeric" title="enezmeric"><img src="https://avatars.githubusercontent.com/u/109591303?v=4&amp;s=112" width="56" height="56" alt="enezmeric's GitHub profile" title="enezmeric" /></a>
  <a href="https://github.com/F123Dash" title="F123Dash"><img src="https://avatars.githubusercontent.com/u/185964408?v=4&amp;s=112" width="56" height="56" alt="F123Dash's GitHub profile" title="F123Dash" /></a>
  <a href="https://github.com/gpartin" title="gpartin"><img src="https://avatars.githubusercontent.com/u/17169260?v=4&amp;s=112" width="56" height="56" alt="gpartin's GitHub profile" title="gpartin" /></a>
  <a href="https://github.com/henrivalle" title="henrivalle"><img src="https://avatars.githubusercontent.com/u/23500676?v=4&amp;s=112" width="56" height="56" alt="henrivalle's GitHub profile" title="henrivalle" /></a>
  <a href="https://github.com/jay23606" title="jay23606"><img src="https://avatars.githubusercontent.com/u/4602056?v=4&amp;s=112" width="56" height="56" alt="jay23606's GitHub profile" title="jay23606" /></a>
  <a href="https://github.com/jrHoss" title="jrHoss"><img src="https://avatars.githubusercontent.com/u/103708924?v=4&amp;s=112" width="56" height="56" alt="jrHoss's GitHub profile" title="jrHoss" /></a>
  <a href="https://github.com/kartikbhai23" title="kartikbhai23"><img src="https://avatars.githubusercontent.com/u/178131891?v=4&amp;s=112" width="56" height="56" alt="kartikbhai23's GitHub profile" title="kartikbhai23" /></a>
  <a href="https://github.com/Kintan-mamik07" title="Kintan-mamik07"><img src="https://avatars.githubusercontent.com/u/236899224?v=4&amp;s=112" width="56" height="56" alt="Kintan-mamik07's GitHub profile" title="Kintan-mamik07" /></a>
  <a href="https://github.com/MarcosBrum" title="MarcosBrum"><img src="https://avatars.githubusercontent.com/u/73130791?v=4&amp;s=112" width="56" height="56" alt="MarcosBrum's GitHub profile" title="MarcosBrum" /></a>
  <a href="https://github.com/matteus-dev1" title="matteus-dev1"><img src="https://avatars.githubusercontent.com/u/315605436?v=4&amp;s=112" width="56" height="56" alt="matteus-dev1's GitHub profile" title="matteus-dev1" /></a>
  <a href="https://github.com/MaverikVoid" title="MaverikVoid"><img src="https://avatars.githubusercontent.com/u/179795741?v=4&amp;s=112" width="56" height="56" alt="MaverikVoid's GitHub profile" title="MaverikVoid" /></a>
  <a href="https://github.com/mbhavyaa" title="mbhavyaa"><img src="https://avatars.githubusercontent.com/u/183535362?v=4&amp;s=112" width="56" height="56" alt="mbhavyaa's GitHub profile" title="mbhavyaa" /></a>
  <a href="https://github.com/Mr-Neutr0n" title="Mr-Neutr0n"><img src="https://avatars.githubusercontent.com/u/64578610?v=4&amp;s=112" width="56" height="56" alt="Mr-Neutr0n's GitHub profile" title="Mr-Neutr0n" /></a>
  <a href="https://github.com/prathmeshdatarv16-del" title="prathmeshdatarv16-del"><img src="https://avatars.githubusercontent.com/u/309452577?v=4&amp;s=112" width="56" height="56" alt="prathmeshdatarv16-del's GitHub profile" title="prathmeshdatarv16-del" /></a>
  <a href="https://github.com/sanjana658" title="sanjana658"><img src="https://avatars.githubusercontent.com/u/196074683?v=4&amp;s=112" width="56" height="56" alt="sanjana658's GitHub profile" title="sanjana658" /></a>
  <a href="https://github.com/ShravyaHegade" title="ShravyaHegade"><img src="https://avatars.githubusercontent.com/u/250673415?v=4&amp;s=112" width="56" height="56" alt="ShravyaHegade's GitHub profile" title="ShravyaHegade" /></a>
  <a href="https://github.com/Subhadip-Paul2006" title="Subhadip-Paul2006"><img src="https://avatars.githubusercontent.com/u/189087125?v=4&amp;s=112" width="56" height="56" alt="Subhadip-Paul2006's GitHub profile" title="Subhadip-Paul2006" /></a>
  <a href="https://github.com/v3ravani" title="v3ravani"><img src="https://avatars.githubusercontent.com/u/150597766?v=4&amp;s=112" width="56" height="56" alt="v3ravani's GitHub profile" title="v3ravani" /></a>
</p>

**Additional community contributors and issue reporters**

<p>
  <a href="https://github.com/Dragver9875" title="Dragver9875"><img src="https://avatars.githubusercontent.com/u/173621785?v=4&amp;s=112" width="56" height="56" alt="Dragver9875's GitHub profile" title="Dragver9875" /></a>
  <a href="https://github.com/michaltakac" title="michaltakac"><img src="https://avatars.githubusercontent.com/u/6513576?v=4&amp;s=112" width="56" height="56" alt="michaltakac's GitHub profile" title="michaltakac" /></a>
  <a href="https://github.com/nishankchandoliya" title="nishankchandoliya"><img src="https://avatars.githubusercontent.com/u/163041961?v=4&amp;s=112" width="56" height="56" alt="nishankchandoliya's GitHub profile" title="nishankchandoliya" /></a>
</p>

This community acknowledgement is based on public repository activity, not contribution
counts or a claim that every submission has been accepted. See the [merged PR history](https://github.com/PINNeAPPle-Labs/PINNeAPPle/pulls?q=is%3Apr+is%3Amerged),
[issue tracker](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues) and [GitHub contributors](https://github.com/PINNeAPPle-Labs/PINNeAPPle/graphs/contributors)
for the underlying records. The list is maintained as a living acknowledgement; if we have missed
a contribution, please let us know. Want to join in? Start at the [Contributor Hub](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3759).

## Contributing and support

Contributions are welcome: see [CONTRIBUTING.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/CONTRIBUTING.md) for the development setup, tests and pull request
rules, and [CODE_OF_CONDUCT.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/CODE_OF_CONDUCT.md). Report bugs and request features in the
[issue tracker](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues); report security problems privately as described
in [SECURITY.md](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/1bbe731e7a736aa8165fe264a0d16860cf171c14/SECURITY.md).

If this project makes sense to you, **give it a star** ⭐: it helps grow the ecosystem and attract contributors.

<div align="center"><sub>Built for researchers and engineers who take physics seriously.</sub></div>
