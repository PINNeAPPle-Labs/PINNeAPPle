- **The Julia bridge**: `pinneapple_simulation.julia` -- one lazy Julia session and one pinned environment
  (`pinneapple_simulation/julia/Project.toml`, installed with `Pkg.instantiate` on first use, with a progress
  message) shared by every Julia integration, and SciML behind one call: `integrate(f, y0, t, backend="julia",
  alg="Rodas5P")` runs DifferentialEquations.jl with the same signature, the same result mapping and backend-neutral
  `method=` families as `backend="scipy"`, forward sensitivities (`rhs=` as Julia source, `params=`,
  `sensitivity="forward"`), a ModelingToolkit thermal-fluid circuit built from acausal components with its
  closed-form steady-state check, a sweep into a dataset, and an accuracy-against-wall-time table of SciPy and Julia
  on the Hairer-Wanner problems. Without `juliacall` every Julia call raises `JuliaNotAvailable`, whose message names
  the install (`pip install "pinneapple[julia]"`, the new extra) and where Julia's packages go; everything that does
  not need Julia keeps working.
