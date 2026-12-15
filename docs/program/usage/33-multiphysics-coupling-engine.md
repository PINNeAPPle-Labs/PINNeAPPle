# 33 — Multiphysics coupling engine

The two things a coupled run has to be able to say: what left one side arrived at the other, and whether the seam
stopped moving before the loop stopped. `transfer_1d`/`transfer_2d` move a field by overlap rather than by
interpolation, so the integral is preserved exactly on two discretisations that are not refinements of each other;
`coupling.convergence()` reports one shape for all three strategies — one-way, Gauss-Seidel and monolithic — with
the interface residual and the measured contraction rate. The modules are
`pinneapple_simulation.multiphysics.transfer` and `.coupling`; `pp.multiphysics` is the door onto the wider package.

## Template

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

**What to expect.** The field arriving as `[1. 1. 2. 2. 3. 3.2 4. 4.]` with `1.0 0.0` covered, then
`2.5 2.5 0.0 4.4e-16` — the integral before and after are the same number, a constant field arrives as the same
constant to round-off, and the conservation costs first order: `0.05625`, then `[1.0, 1.0, 1.0]` over 4/8/16/32 cells, which is
the honest price measured rather than promised. The 2-D interface conserves its area integral too: `6.5 6.5`.

A coupled answer is one when the interface stopped moving, not when the loop stopped:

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

**What to expect.** `gauss_seidel_omega_0.5 50 True contracting True 4.8e-07` — a run that contracted, with the
rate measured from its own residual history and the interface residual inside the 1e-10 tolerance. One-way is
reported as what it is: `one_way 1 not iterated 1.0` — it never iterated, and the seam it leaves has a residual of
1.0 rather than an empty history. The stalled run is `CouplingNotConverged - True`: it stopped after three iterations with the seam
still moving, so it is not returned as an answer.

## Where it lives

- `pinneapple_simulation/multiphysics/transfer.py` — `transfer_1d`, `transfer_2d`, `check` (conservation,
  constant preservation, first-order accuracy, uncovered measure); the transfer is overlap-based, which is what
  makes the integral exact on a non-matching interface.
- `pinneapple_simulation/multiphysics/coupling.py` — `Participant`, `one_way`, `gauss_seidel`, `monolithic`,
  `convergence`, `require_converged`, `CouplingNotConverged`.
- `pinneapple_simulation/multiphysics/` — `Coupling`, `CoupledCase`, `COUPLINGS`, `CASES` (also exported as
  `pp.multiphysics`), and `pinneapple_systems.cosimulation` for the graph and engine.
- Tests: `tests/test_interface_transfer.py` (the four transfer measures and the three coupling reports).
