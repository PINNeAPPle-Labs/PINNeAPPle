A sparse regression over a library of candidate terms always returns *something*. Give it enough columns and it
fits the noise; give it a term whose units cannot possibly add up and it fits that too, and the result looks like
physics — `du/dt = -1.2 u + 0.03 u²` — which is exactly why nobody should read it as physics without two checks.

`pinneapple_analysis.inverse_problems.discovery` adds them, on top of the existing `SINDyIdentifier` rather than
beside it.

**Independent data.** The fit is made on part of the record and the equation is measured on the part it never saw.
`train_residual` says the regression converged; `holdout_residual` says the equation predicts, and `generalises`
is False when the held-out error is more than ten times the fitted one. The split is **chronological** by default:
for a trajectory, a random split puts a sample one time step away from its neighbour in the training set, which is
a leak. `split="random"` is there for a record of unrelated samples.

**Dimensional consistency.** Every candidate declares the dimensions of the contribution it makes — coefficient
included, since a fitted coefficient is a number and numbers have no unit. A column of `u` in metres that enters an
equation for `du/dt` in m/s is `[m s^-1]`, with the rate constant's 1/s behind it; a candidate contributing
`[m² s^-1]` cannot appear in that sum, whatever the regression liked about it. Declaring nothing makes the report
say the check was NOT run, never that it passed.

Both are reported, never repaired: a consistent, predictive equation can still be a coincidence, and an
inconsistent one cannot be a law.

`sindy` and `pde_find` are on `pp.discover` by name. `pde_find` takes the spatial-derivative columns from the
caller and does not estimate them — the stencil and the filter are a modelling choice, and a discovery that quietly
made one would be reporting its own preprocessing as the equation.
