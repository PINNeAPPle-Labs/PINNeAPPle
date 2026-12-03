# Tasks you can run

These pages start with a small, reproducible case. Copy the Python block on each page into a
fresh directory after [installing PINNeAPPle](../installation.md). The examples are smoke checks,
not accuracy claims for a production problem.

| Task | Example |
|---|---|
| [Solve a PDE with a PINN](pinn.md) | Train and query a small Burgers field |
| [Train a neural operator](operator.md) | Learn a mapping between sampled periodic fields |
| [Validate against a reference](validate.md) | Check an analytic Laplace field and a perturbed field |
| [Run an industrial preset](industrial.md) | Check a water-hammer case for a steel water main |
| [Import and mesh STEP](step.md) | Mesh a simple, known solid with optional Gmsh and meshio |
| [Run a finite-element study](fem.md) | Compare a 2-D Poisson solution with a manufactured solution |
| [Solve an inverse problem](inverse.md) | Recover a heat-transfer coefficient from synthetic sensors |
| [Quantify uncertainty](uncertainty.md) | Measure spread across stochastic predictions |

See [guarantees and limits](guarantees.md) before transferring a result to another geometry,
physical regime, backend or type of data.
