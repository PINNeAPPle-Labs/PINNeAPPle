import tempfile
from pathlib import Path

from pinneapple_simulation.external_solvers import get_solver
from pinneapple_simulation.external_solvers.contract import SolverCase

tips = {}
with tempfile.TemporaryDirectory() as workdir:
    for name in ("calculix", "solid-fem"):
        solver = get_solver(name, workdir=Path(workdir) / name)
        solver.prepare(SolverCase.cantilever())
        solver.run()
        status = solver.wait(timeout=300.0)
        results = solver.results()
        tips[name] = results.scalars["max_displacement"]
        print(name, status.state, results.version, results.backend, sorted(results.units))

print({name: round(tip, 9) for name, tip in tips.items()}, round(abs(tips["calculix"] / tips["solid-fem"] - 1), 6))
