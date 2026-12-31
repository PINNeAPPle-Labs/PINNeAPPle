# Inference-Time Physics-Constrained PDE Defect Correction

`pinneapple_analysis.surrogate.defect_correction` provides a model-agnostic, inference-time
defect correction layer for frozen neural surrogates (PINNs, FNOs, DeepONets, GNNs, or any
other callable predictor) without retraining or mutating model weights.

## Scope (first pass)

The initial implementation targets **1-D semilinear parabolic (reaction–diffusion) PDEs**:

$$\partial_t u - D\,\partial_{xx} u - R(u) - f(x, t) = 0, \qquad (x, t) \in \Omega \times [t_0, T]$$

with:

- **Boundary conditions**: periodic (`"periodic"`), Dirichlet (`"dirichlet"`), or Neumann (`"neumann"`).
- **Spatial operators**: 2nd-order finite differences (`"fd2"`) or Fourier spectral Laplacian (`"spectral"`, periodic only).
- **Temporal integration**: $\theta$-scheme ($\theta = 0.5$ Crank–Nicolson by default, or $\theta = 1.0$ Backward Euler).
- **Reactions**: built-in `"allen_cahn"` ($u - u^3$), `"fisher"` ($u(1 - u)$), `"none"` (pure diffusion), or any user-supplied callable $R(u)$ (with optional analytic $R'(u)$).
- **Physical admissibility**: optional box constraints `bounds=(u_min, u_max)` enforced via projection.

## Method

Given a frozen surrogate output $\hat{u}$, the signed equation-level defect is evaluated across the
discrete PDE, initial condition, and boundary conditions (`compute_defect`). Following the
structure-preserving Law of Defect, the error $\delta u = u - \hat{u}$ obeys a semilinear parabolic
equation of the same structure driven by the negative signed residual $-r(\hat{u})$.

Each outer iteration solves the causal block-lower-bidiagonal space-time linearized system using
one of two formulations (`DefectConfig.formulation`):

- **`"newton"`** (default): direct causal Law-of-Defect solve $A_{n+1}\delta u^{n+1} = -r_n + B_n \delta u^n$
  via $O(N_t N_x)$ sparse tridiagonal solves (`"sparse"`) or preconditioned matrix-free GMRES (`"matrix_free"`).
- **`"constrained_qp"`**: regularized SPD normal-KKT quadratic program
  $(A_{n+1}^\top W A_{n+1} + \lambda I)\,\delta u^{n+1} = A_{n+1}^\top W\,\text{rhs}$, solved via sparse
  factorization or matrix-free Conjugate Gradient (exact JVP + adjoint-JVP) with optional Jacobi,
  spectral, or 1-D geometric multigrid V-cycle preconditioning (`preconditioner="multigrid"`).

Every outer step is protected by trust-region scaling, Armijo backtracking damping, admissibility
projection, and **safe fallback** to the best previously accepted state if a linear solve fails or
cannot decrease the residual.

## Usage

```python
import numpy as np
from pinneapple_analysis.surrogate import (
    BoundarySpec,
    DefectConfig,
    FrozenSurrogateCorrector,
    SemilinearParabolicProblem,
)
from pinneapple_simulation.numerical_solvers.reaction_diffusion import ReactionDiffusion1D

solver = ReactionDiffusion1D("allen_cahn", diffusion=1e-2, n=64, length=2.0, dt=0.05)
u0 = solver.step(solver.initial_state(seed=101, amplitude=0.35, modes=6), 40)
ref = solver.trajectory(u0, n_frames=20, every=1)
t = np.arange(len(ref)) * solver.dt

problem = SemilinearParabolicProblem(
    x=solver.x,
    t=t,
    u0=u0,
    diffusion=1e-2,
    reaction="allen_cahn",
    boundary=BoundarySpec("periodic"),
    spatial_scheme="spectral",
    theta=0.5,
    bounds=(-1.05, 1.05),
)

# Wrap any frozen surrogate (mode="coords" for PINNs, "stepper" for autoregressive operators,
# or "problem" for general callables):
corrector = FrozenSurrogateCorrector(frozen_surrogate, mode="stepper", config=DefectConfig(max_iter=8))
comparison, result = corrector.evaluate(problem, ref, case_name="allen_cahn_101")
print(comparison.status, comparison.win, comparison.rel_l2_before, "->", comparison.rel_l2_after)
```

## Honest Evaluation & Failure Modes

`evaluate_defect_correction` enforces a strict rule: **a lower PDE residual never counts as a win
if the solution error against the known reference increases**.

Run the reproducible 1-D Allen–Cahn benchmark:

```bash
python benchmarks/reaction_diffusion_defect_correction.py
```

The benchmark trains and freezes held-out FNO and DeepONet steppers plus an in-instance
coordinate MLP PINN (trained via `pinneapple_neural.trainer.Trainer`, verifying unchanged
SHA-256 weight digests) against the 4×-refined spectral ETDRK4 reference (`ReactionDiffusion1D`).
On the same output grid and error metric, it compares **surrogate alone**, **surrogate + defect
correction (end-to-end)**, and **direct numerical solvers** (ETDRK4, Crank–Nicolson FD2 sparse,
and Crank–Nicolson spectral) with documented tolerances and **median / p95 wall-clock latency**
over repeated runs. It also tests explicit failure modes:

- **Misspecified physics parameter** ($D_{\text{corr}} = 5 D$) and **under-resolved coarse
  discretization** (Backward Euler at $\Delta t = 0.50$ on an already-accurate surrogate): both
  drive the discrete PDE residual down by orders of magnitude while *increasing* reference error,
  and are flagged as `status="residual_only_error_degraded"` (`win=False`).
- **Early stall** (tight trust region under severe corruption): halts cleanly with an explicit
  `stall_reason`.
- **Singular linearized slab** ($\Delta t = 1.0, \theta = 1.0$ around $u = 0$): backtracking rejects
  the non-descending step and falls back safely to the frozen surrogate (`status="fallback"`,
  `win=False`).

## Supported PDE Families

- **1-D semilinear parabolic (reaction–diffusion)** (`SemilinearParabolicProblem`, `correct_semilinear_parabolic`, `FrozenSurrogateCorrector`):
  $\partial_t u - D\,\partial_{xx} u - R(u) - f(x, t) = 0$ with periodic, Dirichlet, or Neumann BCs, `"fd2"` or `"spectral"` spatial operators, $\theta$-scheme time stepping, built-in (`"allen_cahn"`, `"fisher"`, `"none"`) or custom reactions, and optional admissibility bounds.
- **2-D variable-coefficient linear & semilinear elliptic** (`Elliptic2DProblem`, `run_defect_correction`, `FrozenMultiFamilyCorrector`):
  $-\nabla \cdot (a(x, y) \nabla u) + c(u) - f(x, y) = 0$ with conservative 5-point finite volumes, Dirichlet or periodic BCs, sparse direct or matrix-free GMRES/CG, and an optional 2-D Galerkin geometric multigrid V-cycle preconditioner (`preconditioner="multigrid"`) using exact interior/boundary block factorization (SPD factored $M_J^{-1} W^{-1} M_{J^\top}^{-1}$ for `constrained_qp` CG).
- **1-D quasilinear viscous Burgers** (`Burgers1DProblem`):
  $\partial_t u + \tfrac{1}{2}(u^2)_x - \nu\,\partial_{xx} u - f(x, t) = 0$ with exact nonlinear convection Fréchet derivative and periodic or Dirichlet BCs.
- **Coupled 2-species 1-D nonlinear reaction–diffusion** (`CoupledReactionDiffusion1DProblem`):
  built-in FitzHugh–Nagumo (`"fitzhugh_nagumo"`), Gray–Scott (`"gray_scott"`), or custom coupled reactions solved with fully coupled $2 N_x \times 2 N_x$ block Jacobians and periodic or Neumann BCs.
- **Unstructured 2-D P1 FEM & weighted graph-Laplacian elliptic** (`GraphEllipticProblem`):
  semilinear elliptic PDEs over arbitrary 2-D triangular meshes (`from_structured_triangulation`, `from_delaunay` with automatic boundary detection) or weighted undirected graphs, directly compatible with frozen GNN / MeshGraphNet surrogates.

Any custom PDE family implementing `DefectProblemProtocol` can reuse `run_defect_correction` directly.

### Constraint Precedence (`enforce_bc=False` vs. `enforce_bounds=True`)

When `enforce_bc=False` on Dirichlet elliptic problems (`Elliptic2DProblem`, `GraphEllipticProblem`),
boundary degrees of freedom are eliminated from the linear defect solve so in-bounds frozen boundary
values experience **zero drift** (`0.0`) under both Newton and regularized `constrained_qp`. If
admissibility box bounds are also enabled (`enforce_bounds=True` with `problem.bounds` set) and the
initial surrogate prediction already places a boundary value *outside* `problem.bounds`, **global
admissibility projection takes precedence**: the initial state is clipped into `problem.bounds`
before the first Newton/QP step, and every subsequent interior defect step preserves that projected
boundary value exactly.

## Native PINNeAPPle Integrations (TrustReport, Conservation, Memory & PhysicalProblem)

The audit bridge inherits the native TrustReport policy unless the caller explicitly supplies thresholds. A lower-coverage benchmark may now return `REVIEW` even with all executed checks passing; missing evidence is not approval.

The graph/FEM constructor validates finite coordinates, forcing, coefficients, integer connectivity, and non-orphan FEM nodes. Each connected component must have a Dirichlet pin; unsupported nullspace cases are refused rather than silently regularized.

`pinneapple_analysis.surrogate.defect_integration` connects defect correction directly to PINNeAPPle's PDE definitions and audit layer:

- **`run_defect_correction_profiled` & `measure_conservation_drift`**: profile `tracemalloc` peak memory and discrete conservation-law drift (e.g., total mass on periodic viscous Burgers or pure diffusion) alongside residuals and reference error. The peak is `None` when a caller's tracer is already running, preserving its global high-water mark. Custom invariants must evaluate the specified physical initial state or provide a finite `reference_initial`; the predicted initial state is not a reference.
- **`defect_correction_to_trust_report`**: translates defect-correction diagnostics into a native `pinneapple_analysis.trust.TrustReport` (`APPROVED` / `REVIEW` / `REJECT`) using the `supports` / `contradicts` / `not_run` check vocabulary; residual-only error degradation and PDE residual degradation both emit critical `contradicts` checks (`REJECT`).
- **`problem_from_pde_declaration` & `problem_from_physical_problem`**: construct defect-correction problems directly from `PDEDeclaration` specs or native `pp.PhysicalProblem.from_preset(...)` instances (`burgers_1d`, `poisson_2d`, `laplace_2d`, and scalar 1-D heat/diffusion specs with explicit coefficients and initial/Dirichlet conditions). The bridge composes callable/all/generic boundary-tag selectors over the native point set, requires consistent complete coverage, and refuses unsupported PDE parameters, geometry, mixed conditions and unspecified reaction terms. Use an explicit defect problem for more general cases.

Run the unstructured GNN, conservation/memory profiling, and `TrustReport` audit benchmark:

```bash
python benchmarks/graph_and_audit_defect_correction.py
```

## Multi-Family Benchmark

Run the Pass-2 multi-family benchmark with real frozen PyTorch surrogates (`VanillaPINN` via `Trainer` on 2-D semilinear elliptic, held-out FNO on 1-D viscous Burgers, held-out coupled MLP on 2-species FitzHugh–Nagumo) and direct-solver baselines:

```bash
python benchmarks/multifamily_defect_correction.py
```

The benchmark verifies unchanged SHA-256 weight digests for every surrogate, compares 1-iteration and full correction against direct sparse / multigrid / Crank–Nicolson baselines with median and p95 latencies, and checks both honest failure modes:

- **Misspecified 2-D diffusivity** (`elliptic_2d_misspecified_a`): residual drops by $\sim 10^{13}\times$ while reference error rises $\to$ `status="residual_only_error_degraded"` (`win=False`).
- **Zero-initial-PDE FitzHugh–Nagumo equilibrium** (`failure_fhn_zero_initial_pde`): 1-step correction lowers combined merit by repairing the initial condition while raising PDE residual $\to$ `status="pde_residual_degraded"` (`win=False`).

## Provenance

This module is an independent Apache-2.0 implementation inspired by:

- Fan, Z., Sun, Y., Yang, S., & Lu, Y. (2026). *Physics-Informed Inference Time Scaling for Solving
  High-Dimensional Partial Differential Equations*. ICLR 2026 (SCaSML).
- Pervez, A., Locatello, F., & Gavves, S. (2024). *Mechanistic Neural Networks for Scientific
  Machine Learning*. ICML 2024; and Pervez, A., Gavves, E., & Locatello, F. (2025). *Mechanistic
  PDE Networks for Discovery of Governing Equations*. ICML 2025.
