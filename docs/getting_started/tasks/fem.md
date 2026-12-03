# Run a finite-element study

Use a manufactured Poisson solution to detect errors in source sign, boundary conditions or mesh handling.
This checks a scalar, 2-D case, not a general claim for CFD, nonlinear mechanics or external solvers.
For a separately scoped OpenFOAM example see the [Ahmed body study](../../guides/ahmed_body_end_to_end.md).

~~~python
import numpy as np
import pinneapple as pp
from pinneapple_physics import ProblemBuilder

def exact(x):
    return np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])

def source(x, ctx=None):
    return -2 * np.pi**2 * exact(x)

builder = ProblemBuilder("poisson_check").domain(x=(0, 1), y=(0, 1)).fields("u").pde("poisson")
for face in (("x", "min"), ("x", "max"), ("y", "min"), ("y", "max")):
    builder = builder.bc(kind="dirichlet", field="u", value=0.0, on=face)

grid = np.linspace(0, 1, 11)
points = np.column_stack([a.ravel() for a in np.meshgrid(grid, grid, indexing="ij")])
solution = pp.solve(builder.build(), method="fem", ctx={"source_fn": source}, n=16)
error = np.max(np.abs(solution.predict(points).ravel() - exact(points)))
print(f"maximum absolute error: {error:.6g}")
assert error < 0.02
~~~
