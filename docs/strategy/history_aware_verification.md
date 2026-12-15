# History-aware verification — checking models that depend on what happened before

> **Status:** proposal and roadmap. Source: the questions Alireza raised about neural constitutive models
> (thermodynamic consistency, internal variables, loading history), written up as a development front on
> 2026-11-28.
>
> **This is not an audit.** §2 maps every proposed capability to the code that exists today, and that mapping was
> made by reading the modules — not by running the checks against a constitutive model, which none of them has been
> pointed at yet. Where a row says *exists*, the mechanism is real and tested for fields; none of it has been
> exercised on a history-dependent law.
>
> **Verification status of the literature.** §11 lists the works this front builds on. They were not re-read against
> the primary sources for this document; check a claim against the paper before quoting it outside the repository.
>
> **Scope of this file:** what changes when a model has memory, which capabilities are proposed, what already exists,
> in what order the work goes, and the experiment that would show the difference.

---

## 1. The question this front answers

A validated domain in PINNeAPPle today is a box. `pinneapple_veriphysics.validated_domain.ValidatedDomain` binds
variable bounds, the training set, per-point reference and physics evidence, a radius and a minimum neighbour count,
all tied to one immutable `model_id`. That is the right object for a steady field: *is this input inside the region
where we have measured evidence?*

It is the wrong object for a model with memory — plasticity, fatigue, creep, damage, batteries, chemical reactors,
hysteresis, robotics with contact, a digital twin of a process. There, two trajectories that end in the same state
can deserve different trust: one loading path was in the evidence, the other was not. Same point, different answer.
The domain therefore has to be a set of **states** plus the set of **transitions** between them that the evidence
covers, and the checks have to look at the internal state and its history, not only at the output field.

| | parametric domain (today) | history-aware domain (this front) |
|---|---|---|
| what is validated | a point in the input space | a region of state space **and** the paths into it |
| what a verdict means | this input has evidence | this input **reached this way** has evidence |
| what the check sees | outputs against a reference | outputs, internal variables, and the evolution law |
| when it goes stale | when the model id changes | also when a transition leaves the validated envelope |

The practical reason to care: a steady-field surrogate is validated once and then plugged into a decision. A
constitutive model is plugged into a solver, where it is called at every integration point of every increment. An
error that looks like a small stress offset changes the tangent, the Newton iterations, the time-step, and sometimes
whether the analysis converges at all. "Low average error" and "usable inside an implicit FEM code" are different
claims, and the second one is the one a customer signs for.

## 2. What exists today

Read this before the feature lists: a third of the proposal is already built, for fields, and should be reused
rather than rebuilt.

| Area | In the code today | Status |
|---|---|---|
| History-aware validated domain | [`history_domain.py`](../../pinneapple_veriphysics/history_domain.py): state coverage, path coverage under DTW or Fréchet, admissible transitions, the verdict after each state. [`validated_domain.py`](../../pinneapple_veriphysics/validated_domain.py) keeps the parametric box | **First cut** — states and paths; the deployed, running version is not wired yet |
| Thermodynamic verification | [`thermodynamics.py`](../../pinneapple_veriphysics/thermodynamics.py): Clausius–Duhem, second law, entropy production, first law, stress against the declared free energy, monotone internal variables, residual map along a path. `pinneapple_check` PC101–PC105 keep the field-level conservation | **First cut** — scalar dissipation of a declared ψ; the report is not yet a section of the dossier |
| Constitutive verification | [`constitutive.py`](../../pinneapple_veriphysics/constitutive.py): yield surface by probing, normalised flow angle, Kuhn–Tucker; objectivity and the tangent through the adapter audit; hardening law not covered | **Partial** |
| Bring your own model | [`model_adapter.py`](../../pinneapple_veriphysics/model_adapter.py): torch (analytic Jacobian), ONNX, remote endpoint, any callable, a model with state, plus the `StudyModel` bridge and `check_model` auditing the declarations | **Implemented** — TensorFlow and JAX go through the callable adapter for now, black box |
| Virtual testing laboratory | one protocol, uniaxial stress, in [`constitutive_reference.py`](../../pinneapple_veriphysics/constitutive_reference.py) (`uniaxial_stress_step`); the rest of the list is not built | **Partial** — 1 of 12 protocols |
| Stress testing and falsification | `pinneapple_analysis.validation.arena` (#707): differential evolution, CMA-ES, evasion and false-alarm search, mutation score, ROC/AUC, replayable cases. [`metamorphic.py`](../../pinneapple_analysis/validation/metamorphic.py): symmetry, similarity, invariance, monotonicity. [`robustness.py`](../../pinneapple_veriphysics/robustness.py): extrapolation shells, ensemble spread, weight sensitivity | **Mostly exists** — for fields |
| Solver compatibility | `pinneapple_analysis.verification.convergence` (order, Richardson, GCI) for discretisations. Nothing on Newton compatibility of a learned tangent | **Partial** |
| Uncertainty | `pinneapple_analysis.uncertainty`: `conformal.py`, `quantile.py`, `residual_bound.py`; ensemble spread in `robustness.py`. No trajectory propagation, no risk-coverage curve | **Partial** |
| Automatic domain expansion | `pinneapple_data/active_learning.py` (collocation refinement during PINN training) | **Partial** — not domain expansion |
| Contracts and evidence | `dossier.py`, `evidence_report.py`, `evidence_package.py`, `ledger.py`, `validation_case.py` (append-only revisions, expert review), `model_grade.py`, `scope.py`, `usecase.py`, `maturity.py`; `pinneapple_security.signing` | **Mostly exists** — no declarative contract file |
| Multiscale | [`multiscale.py`](../../pinneapple_veriphysics/multiscale.py): Hill–Mandel and Voigt/Reuss bounds; no RVE-size test | **Partial** |
| Runtime guard | `pinneapple_physics.physics_audit` monitor (OK / WARN / ALARM), `pinneapple_analysis.trust.drift.DriftMonitor` (#114) on served traffic, `darcy_checks` drift monitor. No stateful rollback | **Partial** |

The shape of the gap was consistent: the library knew how to check a *result*, and how to check a *point*. It did
not know how to check a *trajectory*, an *internal state*, or a *transition*. The first implementation (2026-11-28,
see the changelog fragment) closes the three P0 foundations of that gap — the adapter, the history domain and the
thermodynamic engine — and nothing else. It is exercised against the reference J2 law of
[`constitutive_reference.py`](../../pinneapple_veriphysics/constitutive_reference.py) and against synthetic
histories; **no neural constitutive model has been through it yet**, which is the next thing the front has to do.

## 3. The twelve modules

The proposal in the source text is split into twelve modules and counted as 100 features; counted row by row it is
**104**, and the tables and lists below keep every row so the mapping stays honest. Priorities are P0 (unblocks the
demo), P1 (makes it a product) and P2 (breadth). Status is as declared in §2.

### 3.1. History-aware validated domains — P0

| Feature | What it would do | Status |
|---|---|---|
| Trajectory-aware OOD detection | Flag a loading history outside the validated set | implemented |
| State-space validation | Validate regions of physical state space, not only of inputs | implemented |
| Internal state validation | Validate material internal variables | partial — the variables the model declares, not a learned latent state |
| Loading path validation | Validate the histories themselves | implemented |
| History embedding | Represent histories in a latent space | missing |
| Trajectory distance metrics | DTW, Fréchet and physics-weighted distances between paths | implemented (DTW and Fréchet; no physics-weighted distance yet) |
| History-aware uncertainty | Uncertainty conditioned on previous states | missing |
| Dynamic validated domain | Re-evaluate the domain as the system evolves | implemented as `assess_prefixes`; not wired to a running deployment |
| Temporal error accumulation | Track how error grows along a trajectory | partial — the physics audit monitor tracks persistence within a run |
| State transition validation | Check that a transition between states is admissible | implemented (largest normalised step) |

Build on `ValidatedDomain` rather than beside it: the same evidence policy, with the state vector added to the key
and the transition recorded as part of the evidence.

### 3.2. Thermodynamic verification engine — P0

| Feature | What it would do | Status |
|---|---|---|
| First law checker | Energy conservation | implemented — mechanical, with the thermal terms when declared; PC103 / PC105 keep the field-level version |
| Second law checker | Non-negative entropy production | implemented |
| Clausius–Duhem validator | Dissipation inequality `σ : ε̇ − ψ̇ ≥ 0` under the declared hypotheses | implemented |
| Free energy validator | Consistency of the free-energy function | implemented — stress against ∂ψ/∂ε, and ψ along the path |
| Entropy production checker | Production rate along a history | implemented for the Fourier form and for any rate the caller measures |
| Dissipation validator | Flags negative dissipation | implemented |
| Irreversibility checker | Detects an "irreversible" process running backwards | partial — monotone internal variables only |
| Thermodynamic potential consistency | Potentials, forces and fluxes consistent with each other | implemented for the stress/potential pair; not for arbitrary conjugate pairs |
| Thermodynamic residual maps | Space and time map of violations | implemented — the dissipation map is kept per state |
| Thermodynamic compliance report | Report against the declared physical hypotheses | partial — a `CheckReport` with the hypotheses attached; not yet a section of the dossier |

The engine must be architecture-independent: a model that *claims* to embed the second law still gets checked from
outside. The verification cannot be the training.

### 3.3. Constitutive model verification engine — P0

| Feature | What it would do | Status |
|---|---|---|
| Stress–strain consistency | Strain path in, stress path out, checked against a reference law | partial — the reference J2 law is the oracle; no metric against a reference model yet |
| Material objectivity | Indifference to the reference frame | partial — the `Symmetry` metamorphic relation is the mechanism, not applied to constitutive laws yet |
| Material symmetry | Isotropy and anisotropy | partial — the yield-surface spread is one anisotropy signal among several |
| Stress symmetry | Tensor symmetry when the formulation requires it | missing — one comparison, not yet a check |
| Yield surface validation | The yield surface is where the model says it is | implemented — `constitutive.yield_surface` probes the onset from six deviatoric directions and reports their spread |
| Flow rule verification | Normality or the declared non-associated rule | implemented — the angle between the inelastic strain and the deviatoric stress is the measurement |
| Hardening law verification | Isotropic, kinematic, combined | missing |
| Kuhn–Tucker conditions | Complementarity | implemented — no flow on a path that stays inside the surface, flow on one that leaves it |
| Constitutive tangent verification | Algorithmic tangent against autodiff and finite differences | partial — the adapter audits an analytic Jacobian; no algorithmic-tangent check across a step |
| Material stability checker | Stability criteria appropriate to the formulation | missing |
| Polyconvexity assessment | Structural or numerical assessment where it applies | missing |
| Internal variable evolution | The evolution equations of the internal variables | partial — monotonicity, not the evolution law itself |

The algorithmic tangent is the bridge to FEM:

```
C_alg = ∂σ_{n+1} / ∂ε_{n+1}
```

A wrong tangent still converges to the right answer in small steps and stops converging in large ones — which is
exactly the failure a customer reports as "the solver diverges with our material".

### 3.4. External model verification — bring your own model — P0

| Feature | What it would do | Status |
|---|---|---|
| PyTorch adapter | Validate external torch modules | implemented — analytic Jacobian from autograd, float64 |
| TensorFlow / Keras adapter | Validate TF models | partial — through the callable adapter, black box |
| JAX adapter | Differentiable JAX models | partial — through the callable adapter, black box |
| ONNX adapter | Exported graphs | implemented |
| NumPy / callable adapter | Arbitrary Python functions | implemented |
| Remote model adapter | Models behind an API | implemented — `POST {"x": ...} -> {"y": ...}`, no credentials handled here |
| Black-box validation | No architecture access | implemented |
| White-box validation | Gradients and internal states | partial — analytic gradients for torch; the tangent of a stateful step is not exposed |
| Stateful model protocol | An interface for models with memory | implemented |
| Custom physics contracts | User-declared physical requirements | missing — still a proposal, see §3.10 |

This is the commercially decisive module: it decouples VeriPhysics from "models trained with PINNeAPPle". The
adapter should be one object — inputs, outputs, state, gradients, units — and each of the twelve checks above should
consume that object and nothing else.

### 3.5. Material virtual testing laboratory — P0

Uniaxial tension, compression, pure shear, biaxial loading, cyclic loading, non-proportional multiaxial loading,
creep, stress relaxation, ratcheting, temperature-dependent loading, load–unload–reversal, and a generator of
physically admissible random histories. **One of the twelve exists**: `J2Material.uniaxial_stress_step`, which solves
the lateral strain so that the lateral stress is zero — the test a machine runs, and the condition the closed-form
answer assumes. The other eleven are missing.

The output is a report comparing the model against analytical solutions, classical constitutive laws (§5) or
experimental data, over a fixed protocol set, so two models can be compared on the same evidence.

### 3.6. Physics stress testing and falsification — P0

| Feature | What it would do | Status |
|---|---|---|
| Adversarial physics testing | Search admissible inputs that maximise the error | exists — `validation.arena` |
| Worst-case residual search | Find the largest physical violation | exists — evasion search |
| Boundary stress testing | Probe the edge of the validated domain | partial — extrapolation shells |
| Counterexample discovery | Produce a counterexample to a declared property | exists — metamorphic worst sample, arena cases |
| Metamorphic testing | Invariants between transformed inputs | exists — `validation/metamorphic.py` |
| Long-horizon failure search | Failures that appear after many steps | missing |
| Resolution sensitivity | Undue dependence on spatial or temporal resolution | partial — convergence studies for discretisations |
| Physical perturbation testing | Robustness to physical perturbations | exists — weight sensitivity, perturbation generators |

This module is where the front changes the question VeriPhysics asks:

> From *"what is the model's average error?"* to *"under which conditions does this model stop being reliable, and do
> we detect it before the prediction is used?"*

For history-dependent models the missing half is *long-horizon*: the arena searches inputs, not trajectories.

### 3.7. Numerical solver compatibility — P1

Newton–Raphson compatibility, time-step sensitivity, increment consistency, convergence monitoring after swapping
the constitutive law, mesh sensitivity, material-point tests, single-element tests, full-structure tests.
**All missing**, except that `verification.convergence` gives the mesh and time-step machinery for fields, and the
constitutive probes of §3.3 answer the material-point question without a solver.

### 3.8. Physics-aware uncertainty quantification — P1

| Feature | Status |
|---|---|
| Epistemic uncertainty — exists (ensemble spread) |
| Aleatoric uncertainty — partial (quantile regression, residual bound) |
| Trajectory uncertainty propagation — missing |
| Conformal prediction — exists (`uncertainty/conformal.py`) |
| Physics-constrained prediction distributions — missing |
| Failure probability estimation — partial (`residual_bound`) |
| Selective prediction (abstain above a risk limit) — partial (the APPROVED / REVIEW / REJECT gate and `ScopeOfUse`; no abstention at inference) |
| Risk–coverage curves — missing |

### 3.9. Automatic domain expansion — P1

Active-learning acquisition — partial (`pinneapple_data.active_learning`, for collocation, not for domains).
Trajectory sampling — implemented as the proposal half of `domain_expansion`: the unsupported paths furthest from the
evidence, kept apart so five proposals are five experiments. Adaptive domain refinement, solver fallback, automatic
retraining — missing. Domain versioning — partial, through the `model_id` binding and the `ValidationCase` revision
chain. The rule that matters is enforced in code: `expand_after_validation` only enlarges the domain with evidence
that is independent and carries a reference, and keeps a failed observation as evidence that does not support.

The rule that makes this safe: the domain expands only after a **new independent validation**, never because new
data was added.

### 3.10. Physics contracts and evidence reports — P1

| Feature | Status |
|---|---|
| Physics contract schema (declarative file) | implemented — `contracts.PhysicsContract` reads YAML or JSON, refuses an unknown check name and decides `accepted` / `conditional` / `inconclusive` / `rejected` |
| Validation manifest | exists — `evidence_package`, `ledger` (SHA-256, sealed entries) |
| Model validity passport | partial — `model_grade` plus the dossier |
| Evidence tracking | exists — provenance and ledger |
| Validation expiration | missing — a contract is a snapshot; nothing invalidates it when the model changes |
| Reproducibility package | partial — `evidence_package` |
| Digital signature | exists — `pinneapple_security.signing`, signed reports |

The contract is the one piece that does not exist in any form, and it is cheap: the objects already carry the
fields. A first sketch, with illustrative tolerances (real values depend on the application, units and numerical
precision):

```yaml
model:
  name: neural_elastoplastic_model
  type: history_dependent
  physics: solid_mechanics

assumptions:
  small_strain: true
  isothermal: true
  rate_independent: true

required_checks:
  - thermodynamic_dissipation
  - material_objectivity
  - yield_surface_consistency
  - algorithmic_tangent
  - trajectory_ood
  - cyclic_loading

acceptance:
  relative_stress_error_max: 0.02
  negative_dissipation_allowed: false
  out_of_domain_policy: reject

missing_evidence_policy: inconclusive
```

`missing_evidence_policy` is the important line: the same rule as everywhere else in this package — a check that did
not run is `inconclusive`, never a pass.

### 3.11. Multiscale and multiphysics — P2

Micro–macro consistency and Hill–Mandel energy equivalence — implemented in `multiscale.hill_mandel`, with the
Voigt/Reuss bounds an effective property has to obey. RVE validation (is the volume large enough?), homogenisation
verification, thermo-mechanical coupling, damage–plasticity coupling, chemo-mechanical coupling and the cross-physics
energy balance — **missing**.

### 3.12. Runtime physics guard — P0

| Feature | Status |
|---|---|
| Online physics monitoring | partial — `physics_audit` monitor |
| Runtime state guard (block inadmissible states and transitions) | missing |
| Physics drift detection | partial — `trust.drift.DriftMonitor` on served traffic, `darcy_checks` for a conserved total |
| Stateful rollback | missing |
| Safe solver fallback | missing |

Useful in digital twins, control loops, transient simulations and constitutive models inside a solver — which is
why it is P0 even though it is the last module: without it, everything else stops at the offline report.

## 4. Neural constitutive architectures for the library

A new package, `pinneapple_constitutive`, in the shape of the other domain packages (`pinneapple_design`,
`pinneapple_flow`): the same `pp` entry point, the same gates. Proposed family:

| Architecture | Application |
|---|---|
| TANN | Thermodynamically consistent constitutive models |
| Evolution TANN | Internal-variable identification and evolution laws |
| PANN | Constitutive models with physical constraints |
| CANN | Learned constitutive relations |
| Input-convex networks | Convex potentials |
| Polyconvex networks | Hyperelasticity with polyconvex structure |
| Constitutive GRU / LSTM | History-dependent plasticity, materials with memory |
| Minimal state cells | Compact internal-state representations |
| Neural ODE constitutive models | Continuous evolution of internal variables |
| Neural differential equations | History-dependent constitutive dynamics |
| History-aware DeepONet | Operators mapping histories to responses |
| Viscoelastic neural operators | Learned viscoelastic operators |
| Generalised standard material networks | Thermodynamic and dissipative potentials |
| Hybrid physics–neural constitutive models | Classical law plus a learned correction |
| Multiscale constitutive networks | Machine-learned homogenisation |

Not all of these belong in the core. The admission test of §13 of [ROADMAP.md](../../ROADMAP.md) applies: a feature
enters the core only if it strengthens one of the seven planes. A TANN and a classical reference law do; a
multiscale surrogate with a FEM coupling probably does not.

## 5. Reference constitutive library

The library needs laws of its own, as references for datasets, benchmarks and independent validation — the
equivalent of what `pinneapple_analysis.sensitivity.testfunctions` is for sensitivity.

| Category | Models |
|---|---|
| Elasticity | Isotropic, orthotropic and anisotropic Hooke |
| Hyperelasticity | Neo-Hookean, Mooney–Rivlin, Ogden, Yeoh, Gent |
| Plasticity | von Mises J2, Tresca, Drucker–Prager, Mohr–Coulomb |
| Geotechnics | Cam-Clay, Modified Cam-Clay |
| Hardening | Isotropic, kinematic, combined, Chaboche |
| Viscoplasticity | Perzyna, Norton, Johnson–Cook |
| Viscoelasticity | Maxwell, Kelvin–Voigt, Burgers, Prony series |
| Damage | Continuum damage, isotropic and anisotropic |
| Fatigue | Basquin, Coffin–Manson, Miner's rule |
| Creep | Norton–Bailey, temperature-dependent models |
| Thermomechanics | Thermoelasticity, thermoplasticity |
| Advanced materials | Shape memory, crystal plasticity, composites |

Each one should expose, where applicable: incremental integration, internal variables, free energy, dissipation, the
consistent tangent, and automated trajectory generation. The tangent is what makes them usable inside an implicit
solver and what gives the neural models something to be compared against.

## 6. Other engineering domains

The infrastructure is not specific to solid mechanics. One validation layer for states and trajectories, many
applications:

| Domain | What would be validated |
|---|---|
| Batteries | Cycle history, degradation, SOC and SOH |
| Metallurgy | Thermal histories, phase transformation, distortion |
| Oil and gas | Pressure and saturation history, permeability hysteresis |
| Aerospace | Fatigue, thermal cycling, structural loading |
| Automotive | Plasticity, damage, permanent deformation |
| Chemical reactors | Concentration evolution and thermodynamic state |
| Robotics | Dynamic trajectories, contact, previous state |
| Nuclear energy | Thermal evolution, damage and material degradation |
| Biomechanics | Viscoelasticity and tissue remodelling |
| Wind turbines | Accumulated fatigue, cyclic loading, degradation |
| Semiconductors | Thermal history, residual stress, warpage |
| Magnetic materials | Magnetic hysteresis |
| Hydrology | Moisture history and retention hysteresis |
| Additive manufacturing | Solidification, residual stress, thermal history |
| Composites | Damage accumulation and delamination |

## 7. PINNeAPPle Material Studio

A section of the Studio — *Material Model & Verification Studio* — where a user imports a model, picks test
protocols, sees the stress–strain response against the reference, inspects physics violations, explores the
validated domain and exports the report. The mockup from the source text, with illustrative numbers:

```
Neural elastoplastic model                          Conditional
tests passed 18/20 | stress error 1.4 % | physics violations 2

Stress–strain response          Physics verification
  reference ──                    thermodynamic dissipation   passed
  neural model ──                 material objectivity        passed
                                  yield surface consistency   passed
                                  algorithmic tangent         passed
                                  non-proportional path       failed
                                  unseen loading trajectory   failed

Recommended action: expand validation coverage for non-proportional loading before deployment.
```

Everything here is a read view over the same records VeriPhysics already produces: the mockup is not a new data
model. What it adds is the protocol selection and the curves.

## 8. Solver integration

| Solver | Proposed use |
|---|---|
| CalculiX | User-defined constitutive models |
| Code_Aster | Non-linear mechanics, advanced materials |
| FEniCSx | Variational formulations, differentiable models |
| MFront / MGIS | Constitutive behaviour integration |
| OpenSees | Structural plasticity, earthquake engineering |
| Kratos Multiphysics | Constitutive models and multiphysics couplings |
| Abaqus | UMAT / VUMAT adapters |
| a commercial CAE platform | User material adapters |
| MOOSE | Multiphysics and multiscale modelling |

These are proposals, subject to each solver's interfaces, licences and technical feasibility. CalculiX is the one to
try first: there is already an `.inp` / `.frd` bridge, a runner and a local `ccx` in the repository.

## 9. Open source versus Studio

| Component | PINNeAPPle | Studio |
|---|---|---|
| Neural constitutive architectures | yes | integration |
| Classical constitutive models | yes | integration |
| State and trajectory protocols | yes | integration |
| External model adapters | yes | integration |
| Fundamental physics checks | yes | integration |
| Scientific benchmarks | yes | visualisation |
| Basic virtual tests | yes | interface |
| Advanced validated domains | partial | yes |
| Automated failure discovery | basic | advanced |
| Validation campaign orchestration | — | yes |
| Automatic domain expansion | — | yes |
| Enterprise reports | — | yes |
| Approvals and audit | — | yes |
| Runtime monitoring | SDK | platform |
| Managed inference with blocking | SDK | platform |

The rule this table follows is the one already in the repository: the scientific verification algorithms stay open,
the automation, orchestration, traceability, deployment and enterprise tooling are the product.

## 10. Roadmap

| Phase | Name | What it delivers | Exit criterion |
|---|---|---|---|
| 1 | Universal verification foundation | External model adapters (stateful protocol included), the declarative physics contract, state and trajectory validation | A model trained outside PINNeAPPle, exported to ONNX or wrapped as a callable, runs the P0 checks and gets a signed report |
| 2 | Constitutive and thermodynamic verification | Second law, Clausius–Duhem, objectivity, flow rule, hardening, algorithmic tangent | A J2 law with combined hardening passes every check; a deliberately wrong tangent is caught |
| 3 | Virtual testing and falsification | Material test protocols, long-horizon adversarial search, counterexample export | The 3-model demo of §12 produces its table from one command |
| 4 | Solver compatibility and runtime | Newton compatibility, increment consistency, CalculiX adapter, runtime guard | A learned law runs a non-linear CalculiX case and the guard blocks an inadmissible state |
| 5 | Adaptive trust and evidence | Trajectory UQ, risk–coverage, domain expansion with independent re-validation, passport and expiration | A domain expands only through a new validation case, and the report says so |
| 6 | Multiscale physics | Micro–macro, Hill–Mandel, RVE, couplings | A two-scale case passes energy equivalence within a declared tolerance |

Each phase ends with the repository's usual gates: tests, `ruff`, an example with its `experiment.json` and
inventory entry, and a hub run.

## 11. The demonstration

**Can you trust your neural material model? Verified elastoplasticity with PINNeAPPle and VeriPhysics.**

Three models of the same elastoplastic material:

1. a conventional neural constitutive model;
2. a neural constitutive model with thermodynamic consistency built into the architecture (TANN);
3. the thermodynamically consistent model accompanied by VeriPhysics.

The reference is a J2 law with combined hardening. All three are loaded monotonically, cyclically, multiaxially,
non-proportionally, and along trajectories outside the training set.

| Metric | What it shows |
|---|---|
| Stress RMSE | Predictive accuracy |
| Internal-variable error | State consistency |
| Dissipation violations | Thermodynamic admissibility |
| Accumulated error | Temporal stability |
| Constitutive tangent error | Numerical compatibility |
| Newton iterations | Solver convergence |
| False acceptance rate | How often an inadequate prediction is accepted |
| False rejection rate | How often a good prediction is refused |
| Risk–coverage | Accuracy as a function of the coverage allowed |
| Speedup | Real computational gain, **including the verification cost** |

The claim the experiment has to test, not assume: **thermodynamic consistency does not by itself imply predictive
validity**, and external verification adds evidence the architecture cannot give. If the third model does not beat
the second on the false acceptance rate, the front has not earned its place and the document should say so.

The experiment runs today in two parts, in
[`examples/constitutive_trust`](../../examples/constitutive_trust/README.md).

**Part 1, the linear surrogate**: exact on the training path (0.00 MPa, because a linear-hardening uniaxial path is a
straight line), 55.75 MPa wrong on the held-out one, 28 states violating the dissipation inequality against 0 for the
reference law.

**Part 2, two neural constitutive models** trained on four reference paths (monotonic, cyclic, shear, biaxial), on a
held-out cyclic path:

| Model | RMSE in-distribution [MPa] | RMSE held-out [MPa] | Dissipation states, in [of 63] | Dissipation states, held-out [of 69] |
|---|---|---|---|---|
| Reference J2 | 0.0 | 0.0 | 0 | 0 |
| Plain MLP (stateless) | 10.7 | 27.2 | not run | not run |
| Structured hybrid (declared ψ) | 52.7 | 426.9 | 11 | 54 |

The result is the thesis, measured rather than argued. The **most accurate** model in the table is the one with the
least evidence: a stateless network cannot declare a free energy, so the thermodynamic question is not answered for
it at all, and it fails every constitutive probe it can be asked. The **structured** model gives up accuracy, gains
the ability to be asked the question, and answers *no*: 11 negative-dissipation states where it was trained, 54 of
69 where it was not. A structure guarantees the relation it enforces and nothing else.

What is still missing from the experiment of §11 as written: the third model (a TANN with the dissipation enforced by
construction rather than declared), the false-acceptance and false-rejection rates, the risk–coverage curve and the
solver-iteration counts. Those need a full campaign; the table above is the first honest slice of it.

## 12. What this front does not claim

Three kinds of statement get confused in this space, and the documentation must keep them apart:

- **Empirical check** — the checks held on the inputs and trajectories that were run. That is what almost everything
  here produces. It is evidence about a sample, not a statement about the model.
- **Mathematical guarantee** — a property that follows from the formulation, such as a residual-based error bound
  under stated hypotheses. `ScopeOfUse` already labels these `certified`.
- **Formal certification** — an accredited V&V assessment under a standard (ASME V&V 40, NASA-STD-7009A). Nothing
  in this repository is that, and no feature here makes it so.

A VeriPhysics passport says which evidence exists, for which use, produced by which run. It never says the model is
correct.

## 13. References

- Masi, F., Stefanou, I., Vannucci, P., Maffi-Berthier, V. (2021). Thermodynamics-based Artificial Neural Networks
  for constitutive modeling. *Journal of the Mechanics and Physics of Solids*.
- Masi, F., Stefanou, I. (2022). Evolution TANN and the identification of internal variables and evolution equations
  in solid mechanics. *Journal of the Mechanics and Physics of Solids*.
- Linka, K., Hillgärtner, M., Abdolazizi, K. P., Aydin, R. C., Itskov, M., Cyron, C. J. (2021). Constitutive
  Artificial Neural Networks: a fast and general approach to predictive data-driven constitutive modeling by deep
  learning. *Computer Methods in Applied Mechanics and Engineering*.
- Amos, B., Xu, L., Kolter, J. Z. (2017). Input Convex Neural Networks. *ICML*.
- Linden, L., Klein, D. K., Kalina, K. A., Brummund, J., Weeger, O., Kästner, M. (2023). Neural networks meet
  hyperelasticity: an approach to preserve physics. *(polyconvex neural networks — verify venue and year against the
  primary source)*.
- ASME V&V 40-2018 and NASA-STD-7009A: see
  [validation methods reference](../guides/validation_methods_reference.md) §10, where the credibility framing and
  the check-power discussion already live.
- Oberkampf, W. L., Roy, C. J. (2010). *Verification and Validation in Scientific Computing*. Cambridge University
  Press.

## 14. Where it connects

- [Verification and evidence (`pinneapple_veriphysics`)](../core_concepts/veriphysics.md) — the package this front
  extends.
- [Validation methods reference](../guides/validation_methods_reference.md) — every check that exists today, what it
  cannot detect, and the metamorphic and adversarial machinery to reuse.
- [Validation loop](../guides/validation_loop.md) — the case, the revision chain and the dossier a constitutive model
  would be validated under.
- [Seven planes](../architecture/seven_planes.md) and [public namespace](../architecture/public_namespace.md) — the
  admission test for `pinneapple_constitutive` and its public names.
- [ROADMAP.md](../../ROADMAP.md) §14 — the entry in the initiative catalog.
