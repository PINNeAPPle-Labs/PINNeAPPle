`pinneapple_autolab.factory.run_factory` evaluated a campaign one design at a time and reported its cost only as a
plan. It now takes `workers=N` and reports what it spent.

The designs are evaluated on a thread pool and not a process pool on purpose: a solver is usually a subprocess
(OpenFOAM, CalculiX) or a function the caller passed in, and neither survives being pickled into a pool. Each design
already had its own case directory, and the quality-control object is stateless, so the only thing the threads share
is the plan. The rows come back in the order the design of experiments planned them whatever order they finish in —
a dataset whose row order depends on which case ran fastest is a dataset two people cannot compare.

A case that fails is still a rejected row carrying its own reason, so one bad design never takes the campaign down
with it; `tests/test_autolab_factory.py` exercises that with a solver that raises on a chosen design while the rest
of the campaign completes.

`FactoryRun.budget` records the plan against the spend: cases, accepted and rejected, the sum of the rows' own solver
seconds, the wall clock, the worker count and the ratio between the two. The ratio is the only honest speedup claim
available here and it is reported as a measurement, not a promise. It travels into `to_dict()` and so into the run's
record.
