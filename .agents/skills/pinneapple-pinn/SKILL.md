---
name: pinneapple-pinn
description: Formulate and solve PDEs with physics-informed neural networks in PINNeAPPle. Use for custom PDEs, initial and boundary conditions, collocation, physics-only training, inverse coefficients, PINN failure diagnostics, and comparison with exact or classical solvers.
license: Apache-2.0
---

# pinneapple-pinn

## Ground every claim

- Identify the installed PINNeAPPle version (e.g. `python -m pip show pinneapple`) and, if available, the source checkout and its commit (`git rev-parse HEAD`). The published wheel and development branch may differ.
- The paths below are discovery candidates relative to the **PINNeAPPle repository**, not the user's project or this installed skill folder. Locate the checkout (ask for its location if necessary); list/check each path with `git ls-files` or `test -f` and open it before citing it. For remote-only work, check the path at the corresponding Git ref using a repository tool. Never assert a path from memory.
- Read the current API signature, example and dependency requirements; confirm against the installed version with introspection or a bounded smoke run when possible. If the sources or runtime are unavailable, state what is unverified. Do not guess a method ID, model, data format, command, or result.
- Use the library's APIs and existing examples before writing new physics or training code. Do not run installations, downloads, external solvers, large training or live equipment actions without the user's authorization and appropriate resources. Report a blocker or out-of-scope request instead of silently substituting physics.

## Workflow

1. Specify the PDE, independent/dependent variables, dimensions and units, domain geometry, coefficients, scaling/nondimensionalization, every boundary/initial/interface condition and the physical quantities of interest. Check well-posedness and identifiability; for inverse problems distinguish parameter observability from optimization convergence.
2. Inspect `pp.list_presets()` and `pp.card(name)`. When a suitable preset exists, use `pp.solve(problem, method="pinn", **options)` only after verifying the method options. For a custom problem follow the `ProblemBuilder`/PDE specification and collocation example. Match documented PDE kinds and condition selectors. Never convert named mesh boundary tags to box faces by guessing; unresolved geometry is a blocker.
3. Establish an analytical or classical solver baseline when possible. Use `pp.compare` with the same evaluation points and explicit budgets. Choose a supported architecture/trainer; start with a bounded smoke test and increase budget only with evidence. For sharp fronts, high Reynolds number, singularities or multiscale effects, assess classical or hybrid approaches rather than promise a data-free PINN will converge.
4. Track scaled and physical residuals, separate BC/IC losses, sampling density, scale imbalance, seeds and stopping criteria. If training stagnates, inspect residual maps and boundary errors before changing weights, sampling or architecture. Do not tune acceptance thresholds to force a pass.
5. Validate away from training/collocation points via `pp.validate(model, {"pinn": preset_name})` for a supported preset or the verified custom problem contract. Compare independent references, finite values, fresh-point PDE residual, conditions, conservation, nontrivial solution/energy and other applicable failure checks. For inverse tasks check uncertainty, independent observations and identifiability. Retain FAIL/WARN/NOT APPLICABLE reasons.

## Deliver

The problem specification, verified API and reproducible config, budget/seed/device, independent reference and error metrics, separate physical checks, unresolved conditions and actual decision; if not run, provide a plan explicitly marked unexecuted.

## Repository references

- `GETTING_STARTED.md` — solve, compare, custom and inverse recipes.
- `examples/quickstart/02_solve_and_compare.py` — baseline + PINN comparison.
- `examples/quickstart/04_own_problem_and_data.py` — custom heat equation and collocation.
- `docs/guides/choosing_a_method.md` — PINN/solver tradeoffs.
- `docs/guides/pinn_validation.md` — independent validation and failure modes.
- `examples/surrogate_pipeline/02_physics_only_pinn.py` — physics-only pipeline example.
- `examples/quickstart/08_uncertainty_and_validation.py` — deliberately failing validation example.
