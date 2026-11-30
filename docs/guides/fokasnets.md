# Missing boundary data: the Global Relation inside PINN training

`pinneapple_physics.fokasnets` implements the elliptic square construction of **FokasNets**
([arXiv:2611.33549](https://arxiv.org/abs/2611.33549), Georgiou, Shukla, Fokas & Karniadakis): a PINN whose missing
boundary data are not trained but *computed* from the Global Relation of the Fokas method (the unified transform).

## The idea

For a mixed boundary problem the traces of the solution on the boundary are partly prescribed (`u = g_D` on
`Γ_D`, `∂n u = w_N` on `Γ_N`) and partly unknown (the flux on `Γ_D`, the value on `Γ_N`). The Fokas method starts
from one identity, Green's second theorem tested against a harmonic function, that couples **all** of them to the
source:

```text
∫_Ω φ (Δu) dx = ∫_∂Ω (φ ∂n u − u ∂n φ) ds      for every harmonic φ.
```

FokasNets use three ingredients:

1. a **lift** `L(z; d)` that reproduces the Dirichlet data and carries the unknown values `z` by construction, so no
   Dirichlet penalty is needed and the Dirichlet error is at machine precision;
2. a **gate** `β`, zero on the boundary, so the network correction `β v_θ` never disturbs a boundary trace;
3. the **completion**: at every training iteration the unknown trace is the `z` for which the finite Global
   Relation `r(z; θ, d) = K z − b + Q (R(u_A(z)) − F)` vanishes, solved by Gauss-Newton (rule (LS) of the paper),
   warm-started from the previous iteration. Training backpropagates through that solve.

## What is available

```python
from pinneapple_physics.fokasnets import SquareConstruction, SquareGlobalRelation, square_cubic

construction = SquareConstruction()          # 32 Gauss nodes per side, 64 harmonic tests, 128 x 64 relations
gr = SquareGlobalRelation(construction, square_cubic())

gr.trace_error_with_exact_solution()
# {'trace_error': 5.2e-13, 'cond': 7.9, 'exact_residual': 7.5e-13, 'n': 128.0, 'm': 64.0}
```

The first number is the accuracy floor of the construction: the paper's Table 10 reports `3.1e-12` for the same
row, so the assembly here agrees with it. The floor is the first thing to check when a trained model underperforms:
no training can beat the accuracy of the relation it is fed.

```python
from pinneapple_physics.fokasnets.neural import FokasPINN, TrainBudget, evaluate, train_model

model = FokasPINN(construction, gr, hidden=(32, 32), seed=0)
train_model(model, TrainBudget(adam_iterations=1000, quasi_newton_iterations=2000))
evaluate(model)
# {'E_test': 1.79e-08, 'E_interior': 2.26e-08, 'E_dirichlet': 4.67e-16,
#  'E_neumann': 3.37e-07, 'E_missed': 4.40e-10, 'completion_residual': 3.49e-14}
```

`VanillaPINN` and `LiftedPINN` are the two baselines of the paper, trained under the same network, collocation,
optimizer and budget (`VanillaPINN`, `LiftedPINN`, `FokasPINN` share `_Common`, so the comparison is honest by
construction).

## What to watch for

- **The gate enters the loss through its normal derivative.** `β` vanishes on the boundary, but `∂n(β v) = (∂n β) v`
  there; the residual at the boundary is the paper's eq. (79). Getting this wrong leaves the solver with an
  approximation whose flux the network cannot change, and the interior converges far more slowly than it should.
- **The volume term interpolates the source through the interior nodes only**, while the boundary terms use the
  corner-pinned trace basis. Using one basis for both makes the relation inconsistent by an amount that looks like a
  quadrature error but does not shrink with resolution; the check
  `trace_error_with_exact_solution()` is what exposes it.
- **The completion is what the model learns from.** If `completion_residual` in `evaluate()` is not near machine
  precision, the trained field is minimising a relation it does not satisfy.

## Scope

The elliptic square only (paper Sec. 5.1, App. B.2). The disk and ball (Fourier and spherical-harmonic traces), the
parallelogram, the evolution constructions of Sec. 5.2 and the operator networks (FONet) are not implemented; each
of them is a new `SquareConstruction`-like object with its own `(K, b, Q)`.

The full comparison against the paper is `examples/reproductions/fokasnets_georgiou2026`, whose `TARGETS.md` freezes
the paper's numbers before any run.
