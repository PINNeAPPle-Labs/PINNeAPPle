# Code verification by manufactured solutions

Asking a solver "is this answer right?" is two different questions, and they need different tools.

**Verification** asks whether the code solves the equations it claims to solve, at the order its scheme claims. It is
answered without any experiment: choose a solution you like, derive the source term that makes it exact, run the
solver on a sequence of finer grids, and measure how fast the error falls.

**Validation** asks whether the equations are the right model of the world. It needs measured data and its
uncertainty, and lives in the lab's validation experiments (ASME V&V 20).

`pinneapple_analysis.verification.mms` is the verification half. It is separate from
[`convergence`](#how-this-differs-from-the-grid-convergence-index) on purpose.

## The three lines of an MMS case

```python
import sympy as sp
from pinneapple_analysis.verification.mms import manufactured_source

x, y = sp.symbols("x y", real=True)
u = sp.Function("u")

exact = sp.sin(sp.pi * x) * sp.sin(sp.pi * y)
source = manufactured_source(-sp.diff(u(x, y), x, 2) - sp.diff(u(x, y), y, 2), exact)
source.expression        # 2*pi**2*sin(pi*x)*sin(pi*y)
```

Choose `u`, write the operator in terms of the field `u(x, y)`, and the source `f` comes out of SymPy. The operator
is substituted with the exact solution, so the derivatives act on the actual expression and a sign or a factor error
in the operator shows up as a wrong source rather than as a mysterious convergence failure.

## What a study measures

At each resolution the harness evaluates the discrete L2 and L-infinity errors of the field against the exact
solution sampled **at the solver's own grid points**, then computes the observed order from one refinement interval,

```
p = log(e_coarse / e_fine) / log(r)
```

with `r` read from the grids the solver actually returned rather than from the resolution numbers: a grid of `n`
nodes on a unit domain has `h = 1/(n-1)`, so 17 and 33 nodes are a factor 2 in spacing but 1.94 in count, and using
the counts biases every order low.

A case records its resolutions, both norms, the observed orders, the formal order and a verdict, so a report can
print a table instead of an `assert`. Three outcomes are refused rather than scored: fewer than three resolutions,
a non-constant refinement ratio, and a solution the discretisation reproduces exactly (no error, no order).

## The table as it stands

```bash
python -m pinneapple_analysis.verification.mms            # every registered case
python -m pinneapple_analysis.verification.mms --coverage # what is still uncovered, and why
```

| case | family | formal order | observed order | resolutions | finest L2 error | verdict |
|---|---|---|---|---|---|---|
| `elliptic1d_poisson` | fdm | 2 | 1.99 | 17, 33, 65 | 1.41e-04 | PASS |
| `fdm_heat_2d` | fdm | 2 | 1.98 | 17, 33, 65 | 1.60e-05 | PASS |
| `fdm_poisson_2d` | fdm | 2 | 1.98 | 17, 33, 65 | 9.89e-05 | PASS |
| `solid_fem_bar_3d` | fem | 2 | 3.91 | 4, 8, 16 | 1.07e-09 | PASS |

The finite-difference cases are the 5-point Laplacian with SOR, the ADI Crank–Nicolson heat solver and the 1-D
three-point elliptic solver. The finite-element case is a transverse-sine displacement field in a cube of 8-node
hexahedra with incompatible modes, loaded by the consistent body force of that field.

A solver that needs to be driven at several resolutions with a source term needs a way to take that source. Two
were added for these cases and are part of the public behaviour: the 2-D finite-difference solver accepts a callable
`source(xx, yy)` in its `pde.params`, and the FEM accepts a callable body force `force(points)` in `load_body`. The
2-D heat solver also now applies the initial condition a problem declares, where it used to start every transient
from zero.

## When the observed order is above the formal one

That is usually a sign the case has not reached its asymptotic range yet, and the harness fails it rather than
celebrating. The exception is declared per case: a uniform mesh with an element that reproduces the manufactured
field better than the generic estimate, such as the C3D8I hexahedron on a smooth field, legitimately converges
faster. Those cases set `order_check="at_least"` and only fail if the order drops below the formal one.

## Adding a case

1. Write `solve(n) -> GridSolution(values, axes)`, where `values` is the field on the solver's own grid and `axes`
   are the coordinate arrays along each axis of `values`.
2. Register it in `CASES` with its family, formal order, resolutions and the text of the source.
3. Remove its line from `NOT_YET_COVERED`, or add one if it cannot be covered and say why.
4. `pytest tests/test_mms_solver_order.py -q` runs every registered case; the parametrised test fails a solver whose
   order does not match its scheme.

## What is still uncovered

`python -m pinneapple_analysis.verification.mms --coverage` prints the list with the reason for each entry. In
short: the OpenFOAM and CalculiX bridges run as separate processes and cannot run in CI; the lattice-Boltzmann
channel solver has inlet/outlet faces with no way to hold a boundary at a prescribed exact value; the SPH/DEM
particle loops have no manufactured solution in the literature with a stated order; and the Archard wear solver is
an ODE in time whose temporal MMS is still to be written.

## How this differs from the grid-convergence index

Both answer questions about discretisation error, and they are not the same question:

- **MMS** (this page) asks whether the *solver* converges at the order claimed, using a solution nobody needs to
  solve for. It is done once per solver, in CI.
- **GCI** (`pinneapple_lab.uq.gci_check`) asks whether *this particular result* is mesh-independent, using three
  meshes of the real case. It is recorded per lab run, and the trust card's uncertainty stage reads it.

A solver can pass MMS and still produce a result with a large GCI band (the mesh of that run is too coarse); a
result can have a small GCI band from a solver whose order is wrong. The two together are what let a number be
reported with a quantified discretisation uncertainty.

**References.** Roache, *Verification and Validation in Computational Science and Engineering* (1998);
Salari & Knupp, *Code Verification by the Method of Manufactured Solutions*, SAND2000-1444 (2000);
Celik et al., ASME J. Fluids Eng. 130(7) (2008) for the observed order from three grids.
