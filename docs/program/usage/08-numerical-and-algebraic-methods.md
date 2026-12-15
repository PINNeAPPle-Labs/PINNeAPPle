# 08 — Numerical and algebraic methods

Two layers, one namespace. **`pp.linalg`** gives the six linear-solver families — LU, QR, Cholesky, CG, GMRES,
BiCGSTAB — as *the same objects* `pinneapple_analysis.numerics.linalg` already had (`pp.linalg.lu_factor is
pinneapple_analysis.numerics.linalg.lu_factor`), beside the operator layer it already carried: `LinearOperator`,
`arnoldi`, `pod`, `modal_analysis`, `condition_estimate`, `adjoint_sensitivity`. **`pp.solvers.families()`** is one
table over FEM/FVM/FDM/BEM/SPH/LBM/spectral/meshless, ODE/DAE, eigenvalue and symbolic, each resolving to its entry
point at call time and carrying the weakest catalogue status of the methods behind it.

## Template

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

**What to expect.**

```
[0.0, 0.0, 0.0]
[-0.0, 0.0, -0.0]
3 3 3
[0.0, -0.0, -0.0]
True True
lu        square, nonsingular; no symmetry needed
qr        any shape; the least-squares answer for a tall matrix
cholesky  symmetric positive definite -- refused otherwise, not silently patched
cg        symmetric positive definite; converges in exact arithmetic in <= n steps
gmres     square, nonsingular, any structure
bicgstab  square, nonsingular; cheaper per iteration than GMRES but may break down
refused: not symmetric: A[0, 1] = 1 but A[1, 0] = 3. Cholesky reads the lower triangle only, so a non-symmetric matrix would factor a different matrix; symmetrise it first (e.g. 0.5 * (A + A.T)) if that was the intent
```

Every family agrees with `numpy.linalg.solve` to the last printed digit on a 3 × 3 SPD system, and the iterative
ones say how many iterations they took (3 = `n`, which is the CG bound in exact arithmetic). Each entry in
`SOLVERS` names what the method *requires*, what it costs and the reference test that settles it — the
precondition is part of the interface, not a footnote. The symmetry check on `cholesky` is the phase's bug fix: the
factorisation reads only the lower triangle, so an asymmetric matrix used to factor a *different* matrix and every
downstream solve was wrong without a word.

The other axis — which families exist, and what the catalogue will vouch for:

```python
import pinneapple as pp

print(pp.solvers.summary())
for row in pp.solvers.table():
    print(f"{row['family']:<10} {row['kind']:<8} {row['status']:<15} {row['reachable']!s:<5} {row['entry']}")
print(pp.solvers.describe("lbm")["note"])
```

**What to expect.**

```
{'families': 12, 'reachable': 11, 'by_status': {'absent': 1, 'not catalogued': 2, 'untested': 1, 'validated': 8}, 'by_kind': {'eigen': 1, 'ode': 2, 'pde': 8, 'symbolic': 1}, 'unreachable': ['bem']}
fdm        pde      validated       True  FDMSolver
fem        pde      validated       True  FEMSolver
fvm        pde      validated       True  FVMSolver
spectral   pde      validated       True  SpectralSolver
lbm        pde      validated       True  LBMSolver
sph        pde      untested        True  SPHSolver
meshless   pde      validated       True  RBFCollocationSolver
bem        pde      absent          False
ode        ode      validated       True  rk4
dae        ode      not catalogued  True  backward_euler
eigenvalue eigen    not catalogued  True  lanczos
symbolic   symbolic validated       True  pde_from_sympy
lattice Boltzmann D2Q9/D3Q19 with Smagorinsky LES
```

Each family carries the **weakest** status among the catalogue methods citing its module — so `sph` reads
`untested` while the solver still resolves, and `bem` is declared absent with a reason rather than resolving to a
neighbour. `summary()` reports the gap as counts (one absent, two not catalogued, one untested), which is the point:
a table that says "supported" everywhere is not a table.

## Where it lives

- `pinneapple_analysis/linalg.py` — the namespace: `LinearOperator`, `arnoldi`, `pod`, `modal_analysis`,
  `condition_estimate`, `adjoint_sensitivity`, `SOLVERS`, and the six solver families bound from below.
- `pinneapple_analysis/numerics/linalg.py` — `lu_factor`/`lu_solve`, `householder_qr`, `cholesky`/`cholesky_solve`,
  `conjugate_gradient`, `gmres`, `bicgstab`, the stationary iterations, `lanczos`, the truncated SVD.
- `pinneapple_solvers/families.py` — `families`, `family`, `describe`, `table`, `summary`.
- `pinneapple_catalog/method_status.json` — the only authority allowed to call a method *validated*.
- Tests: `tests/test_linalg_solvers.py`, `tests/test_solver_families.py`.
