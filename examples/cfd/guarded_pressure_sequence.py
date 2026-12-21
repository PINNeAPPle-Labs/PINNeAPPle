"""Synthetic Poisson sequence. Compare PCG from the last solution and a guarded extrapolation."""
import numpy as np
from scipy.sparse import diags

from pinneapple_simulation.accelerated_foam.guarded import GuardedWarmStart
from pinneapple_simulation.accelerated_foam.ldu import from_csr
from pinneapple_simulation.accelerated_foam.solvers import pcg


def run(n=128, steps=20):
    operator = diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n))
    grid = np.arange(1, n + 1) / (n + 1)
    older = previous = np.zeros(n)
    totals = {"baseline": 0, "guarded": 0, "accepted": 0}
    for i in range(1, steps + 1):
        exact = np.sin(np.pi * grid) + 0.1 * np.sin(4 * np.pi * grid + i / steps)
        system = from_csr(operator, operator @ exact)
        guard = GuardedWarmStart(lambda system, x, old=older: 2 * x - old)
        guess = guard.guess(system, previous)
        totals["accepted"] += int(guard.last["accepted"])
        for label, initial in (("baseline", previous), ("guarded", guess)):
            result = pcg(system, initial, preconditioner="jacobi", tolerance=1e-10)
            if not result.converged:
                raise RuntimeError(f"PCG failed for {label} at step {i}")
            np.testing.assert_allclose(result.x, exact, atol=1e-7, rtol=0)
            totals[label] += result.iterations
        older, previous = previous, result.x
    return totals


if __name__ == "__main__":
    print(run())
