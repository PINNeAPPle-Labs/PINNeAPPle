"""The Hairer-Wanner stiff test set, and SciPy against Julia measured on it (#506).

Three problems from Hairer & Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic
Problems*, 2nd ed., Springer 1996 (the companion test set of that book): Robertson's chemical kinetics, HIRES and
POLLU. Each ODE is written once, as a table of ``coefficient * product(y_i ...)`` terms, and both right-hand sides --
the Python callable and the Julia source -- are generated from that table, so the two back-ends provably solve the
same equations (``tests/test_julia_bridge.py`` also evaluates both forms at the same state and compares them).

The comparison is accuracy against wall time: each problem is solved at a series of tolerances by every back-end,
the error is measured against a reference computed here at ``rtol=1e-13`` (never a quoted number), and the timings
are wall-clock seconds as Python measured them. Two Julia rows are reported, because they answer different
questions: ``julia`` calls the same Python right-hand side SciPy calls (what the bridge costs per step), and
``julia (Julia source)`` hands Julia the right-hand side as source (what the solver does without the crossing).

    from pinneapple_simulation.numerical_solvers.hairer_wanner import benchmark
    result = benchmark()                      # scipy plus julia when the bridge can run here
    print(result.markdown())                  # the table; result.notes says what was not measured and why

Nothing here is reported as validated: the catalog's method status decides that, not this module.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..julia.arrays import state_matrix

__all__ = [
    "BenchmarkResult",
    "StiffProblem",
    "HAIRER_WANNER",
    "POLLUTION_REACTIONS",
    "benchmark",
    "problem",
    "reference_solution",
]

REFERENCE_CITATION = (
    "Hairer & Wanner, Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems, "
    "2nd ed., Springer, 1996 -- the ROBER, HIRES and POLLU test problems"
)


# ---------------------------------------------------------------------------------------------- the problem model
Term = tuple[float, tuple[int, ...]]          # coefficient, and the (1-based) species it multiplies, in order


@dataclass(frozen=True)
class StiffProblem:
    """One test problem: the terms of every equation, the initial state and the integration interval.

    ``equations[i]`` is the list of terms of ``dy_i/dt``; a term with no species is a constant source. Both
    right-hand sides are built from this one table, so they cannot drift apart.
    """

    name: str
    equations: tuple[tuple[Term, ...], ...]
    y0: np.ndarray
    t: tuple[float, float]
    invariant: Callable[[np.ndarray], np.ndarray] | None = None
    invariant_name: str = ""
    source: str = REFERENCE_CITATION

    @property
    def n_states(self) -> int:
        return len(self.equations)

    def rhs(self, t: float, y: Sequence[float]) -> np.ndarray:
        """``dy/dt`` for the Python back-ends (``t`` is unused: all three problems are autonomous)."""
        state = np.asarray(y, dtype=np.float64)
        out = np.empty(self.n_states, dtype=np.float64)
        for i, terms in enumerate(self.equations):
            total = 0.0
            for coefficient, species in terms:
                value = coefficient
                for index in species:
                    value = value * state[index - 1]
                total += value
            out[i] = total
        return out

    @property
    def julia_rhs(self) -> str:
        """The same right-hand side as Julia source for ``integrate(..., backend="julia", rhs=...)``."""
        rows = []
        for terms in self.equations:
            if not terms:
                rows.append("0.0")
                continue
            parts = []
            for n, (coefficient, species) in enumerate(terms):
                text = repr(float(coefficient))
                for index in species:
                    text += f"*u[{index}]"
                parts.append(("" if n == 0 else " + ") + text)
            rows.append("".join(parts))
        return "(u, p, t) -> [" + ", ".join(rows) + "]"

    def saveat(self, n: int = 25) -> np.ndarray:
        """``n`` output times, geometric from ``t0`` to ``t_end``: the states span decades in every problem.

        ``t0`` is always the first of them, and there are exactly ``n`` (a geometric grid cannot start at zero, so the
        grid starts a decade-fraction above it and ``t0`` is prepended).
        """
        t0, t_end = self.t
        if n < 2:
            return np.array([t0], dtype=float)
        if t0 > 0:
            return np.geomspace(t0, t_end, n)
        return np.concatenate(([t0], np.geomspace(t_end * 1e-9, t_end, n - 1)))


def _reactions_to_equations(rate_constants: Sequence[float],
                            reactions: Sequence[tuple[tuple[int, ...], tuple[int, ...]]]) -> tuple:
    """A reaction network as equation terms: every reaction ``rate = k * prod(y[reactant])`` moves one of each
    product into its species and one of each reactant out of it."""
    n_species = max(max(r + p) for r, p in reactions)      # 1-based species indices
    # one term per (species, reactants): a reaction that makes two units of one species contributes 2k, not two
    # terms of k -- the same equation either way, but the combined form is what the reactions say
    collected: list[dict[tuple[int, ...], float]] = [{} for _ in range(n_species)]
    for k, (reactants, products) in zip(rate_constants, reactions, strict=False):
        for species, delta in ([(s, 1) for s in products] + [(s, -1) for s in reactants]):
            row = collected[species - 1]
            key = tuple(reactants)
            row[key] = row.get(key, 0.0) + delta * float(k)
    return tuple(tuple((coefficient, species) for species, coefficient in row.items() if coefficient)
                 for row in collected)


def _robertson() -> StiffProblem:
    k1, k2, k3 = 0.04, 3.0e7, 1.0e4
    return StiffProblem(
        name="robertson",
        equations=(
            ((-k1, (1,)), (k3, (2, 3))),
            ((k1, (1,)), (-k2, (2, 2)), (-k3, (2, 3))),
            ((k2, (2, 2)),),
        ),
        y0=np.array([1.0, 0.0, 0.0]),
        t=(0.0, 1.0e5),
        invariant=lambda y: y.sum(axis=0) - 1.0,
        invariant_name="y1 + y2 + y3 = 1 (elements are conserved)",
    )


def _hires() -> StiffProblem:
    return StiffProblem(
        name="hires",
        equations=(
            ((-1.71, (1,)), (0.43, (2,)), (8.32, (3,)), (0.0007, ())),
            ((1.71, (1,)), (-8.75, (2,))),
            ((-10.03, (3,)), (0.43, (4,)), (0.035, (5,))),
            ((8.32, (2,)), (1.71, (3,)), (-1.12, (4,))),
            ((-1.745, (5,)), (0.43, (6,)), (0.43, (7,))),
            ((-280.0, (6, 8)), (0.69, (4,)), (1.71, (5,)), (-0.43, (6,)), (0.69, (7,))),
            ((280.0, (6, 8)), (-1.81, (7,))),
            ((-280.0, (6, 8)), (1.81, (7,))),
        ),
        y0=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057]),
        t=(0.0, 321.8122),
        invariant_name="",
    )


# POLLU, the 20-species / 25-reaction tropospheric chemistry problem: (reactants, products), 1-based species.
POLLUTION_REACTIONS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
    ((1,), (2, 3)),
    ((2, 4), (1,)),
    ((5, 2), (1, 6)),
    ((7,), (5, 5, 8)),
    ((7,), (8,)),
    ((7, 6), (5, 8)),
    ((9,), (5, 8, 10)),
    ((9, 6), (11,)),
    ((11, 2), (1, 10, 12)),
    ((11, 1), (13,)),
    ((13,), (1, 11)),
    ((10, 2), (1, 14)),
    ((14,), (5, 7)),
    ((1, 6), (15,)),
    ((3,), (4,)),
    ((4,), (16,)),
    ((4,), (3,)),
    ((16,), (6, 6)),
    ((16,), (3,)),
    ((17, 6), (5, 18)),
    ((19,), (2,)),
    ((19,), (1, 3)),
    ((1, 4), (19,)),
    ((19, 1), (20,)),
    ((20,), (1, 19)),
)

POLLUTION_RATES = (0.35, 0.266e2, 0.123e5, 0.86e-3, 0.82e-3, 0.15e5, 0.13e-3, 0.24e5, 0.165e5, 0.9e4,
                   0.22e-1, 0.12e5, 0.188e1, 0.163e5, 0.48e7, 0.35e-3, 0.175e-1, 0.1e9, 0.444e12, 0.124e4,
                   0.21e1, 0.578e1, 0.474e-1, 0.178e4, 0.312e1)


def _pollution() -> StiffProblem:
    y0 = np.zeros(20)
    y0[[1, 3, 6, 7, 8, 16]] = (0.2, 0.04, 0.1, 0.3, 0.01, 0.007)
    return StiffProblem(
        name="pollution",
        equations=_reactions_to_equations(POLLUTION_RATES, POLLUTION_REACTIONS),
        y0=y0,
        t=(0.0, 60.0),
        invariant_name="",
    )


HAIRER_WANNER: dict[str, StiffProblem] = {p.name: p for p in (_robertson(), _hires(), _pollution())}
"""The three problems by name: ``"robertson"``, ``"hires"``, ``"pollution"``."""


def problem(name: str) -> StiffProblem:
    """One problem of the set; ``KeyError`` listing them when the name is not one."""
    key = str(name).lower().strip()
    if key not in HAIRER_WANNER:
        raise KeyError(f"unknown Hairer-Wanner problem {name!r}; the set holds {sorted(HAIRER_WANNER)}")
    return HAIRER_WANNER[key]


# ---------------------------------------------------------------------------------------------- the harness
DEFAULT_TOLERANCES = ((1e-4, 1e-7), (1e-6, 1e-9), (1e-8, 1e-11), (1e-10, 1e-13))


def _error(y: np.ndarray, ref: np.ndarray) -> float:
    """The relative L2 error over the whole trajectory: ``||y - ref|| / ||ref||`` (Frobenius, all states, all times).

    The norm is taken over the trajectory and not per state, which is the convention of a work-precision diagram and
    the only one that stays meaningful here: Robertson's ``y2`` decays to 1e-5 and ``y3`` to 5e-6, so a per-state
    relative error is dominated by the two states that carry almost nothing -- it reads three orders of magnitude
    larger than the error the solver actually made, and it moves with the rounding of those two components rather
    than with the tolerance. :func:`_error_per_state` reports that stricter figure beside it for the record.
    """
    diff = state_matrix(y) - state_matrix(ref)
    return float(np.linalg.norm(diff) / np.linalg.norm(state_matrix(ref)))


def _error_per_state(y: np.ndarray, ref: np.ndarray) -> float:
    """The worst per-state relative L2 error: ``max_i ||y_i - ref_i|| / ||ref_i||`` (see :func:`_error`)."""
    diff = state_matrix(y) - state_matrix(ref)
    norm = np.linalg.norm(state_matrix(ref), axis=1)
    norm = np.where(norm > 0, norm, np.finfo(float).tiny)
    return float(np.max(np.linalg.norm(diff, axis=1) / norm))


def reference_solution(prob: StiffProblem, *, rtol: float = 1e-13, atol: float = 1e-16,
                       backend: str = "scipy", n_points: int = 25) -> np.ndarray:
    """A reference trajectory computed here at ``rtol=1e-13``: the yardstick every row is measured against.

    Computed, not quoted: SciPy's Radau at the tightest tolerance it can hold, unless ``backend="julia"``, which
    runs DifferentialEquations' ``Rodas5P`` at the same tolerances. The two are compared in
    :func:`benchmark` (``result.notes`` records their difference), which is what makes the yardstick believable.
    """
    from .ode_integrate import integrate

    saveat = prob.saveat(n_points)
    run = integrate(prob.rhs, prob.y0, prob.t, backend=backend,
                    alg="Radau" if backend == "scipy" else "Rodas5P",
                    rtol=rtol, atol=atol, t_eval=saveat)
    if not run["success"]:
        raise RuntimeError(f"the reference solve of {prob.name} failed: {run['message']}")
    return run["y"]


@dataclass
class BenchmarkResult:
    """The measured table, the notes about what was not measured, and the references it was measured against."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    reference_agreement: dict[str, float] = field(default_factory=dict)

    def table(self) -> str:
        """The rows as a Markdown table (the format the docs and the report show)."""
        head = "| problem | back-end | alg | rtol | error (rel. L2) | wall [ms] | solve [ms] | nf | steps |"
        rule = "|---|---|---|---|---|---|---|---|---|"
        lines = [head, rule]
        for row in self.rows:
            lines.append(
                f"| {row['problem']} | {row['backend']} | {row['alg']} | {row['rtol']:.0e} | "
                f"{row['error']:.3e} | {1e3 * row['wall_s']:.1f} | {1e3 * row['solve_s']:.1f} | "
                f"{row['nf']} | {row['n_steps']} |")
        return "\n".join(lines)

    def markdown(self) -> str:
        """The table with its notes underneath: what was measured, and what was not and why."""
        out = [self.table()]
        if self.reference_agreement:
            agree = ", ".join(f"{name}: {value:.1e}" for name, value in self.reference_agreement.items())
            out.append(f"\nReference agreement (relative L2 of the SciPy and Julia references): {agree}")
        for note in self.notes:
            out.append(f"\nNote: {note}")
        return "\n".join(out)


def benchmark(problems: Sequence[str] | None = None, *, tolerances: Sequence[tuple[float, float]] | None = None,
              backends: Sequence[str] | None = None, n_points: int = 25) -> BenchmarkResult:
    """Solve every problem at every tolerance with every back-end and measure error against wall time.

    ``backends`` defaults to SciPy plus Julia when the bridge can run here -- when it cannot, the rows are SciPy's
    and ``result.notes`` says the Julia rows were not measured and why (they are never filled in from memory).
    """
    from .ode_integrate import integrate

    result = BenchmarkResult()
    names = list(problems or ("robertson", "hires", "pollution"))
    tolerances = tuple(tolerances or DEFAULT_TOLERANCES)
    wanted = list(backends or ("scipy", "julia"))

    julia_ok = False
    if "julia" in wanted:
        from ..julia import ode as julia_ode
        julia_ok = julia_ode.available()
        if not julia_ok:
            result.notes.append(
                "the Julia rows were not measured: juliacall/Julia is not available here "
                "(pip install \"pinneapple[julia]\"), so the table holds SciPy only")
            wanted = [name for name in wanted if name != "julia"]

    for name in names:
        prob = problem(name)
        saveat = prob.saveat(n_points)
        ref = reference_solution(prob, n_points=n_points)
        if julia_ok:
            ref_julia = reference_solution(prob, backend="julia", n_points=n_points)
            result.reference_agreement[name] = _error(ref_julia, ref)
        for backend in wanted:
            algs = ["Radau"] if backend == "scipy" else ["Rodas5P"]
            for rtol, atol in tolerances:
                for alg in algs:
                    started = time.perf_counter()
                    run = integrate(prob.rhs, prob.y0, prob.t, backend=backend, alg=alg, rtol=rtol, atol=atol,
                                    t_eval=saveat)
                    wall = time.perf_counter() - started
                    result.rows.append(_row(name, backend, alg, rtol, atol, run, ref, wall, prob))
        if julia_ok:
            from ..julia import ode as julia_ode
            for rtol, atol in tolerances:
                run = julia_ode.integrate_expression(prob.julia_rhs, prob.y0, prob.t, "Rodas5P", rtol=rtol,
                                                     atol=atol, t_eval=saveat)
                result.rows.append(_row(name, "julia (Julia source)", "Rodas5P", rtol, atol, run, ref,
                                        run["runtime_s"], prob))
    return result


def _row(name: str, backend: str, alg: str, rtol: float, atol: float, run: dict, ref: np.ndarray, wall: float,
         prob: StiffProblem) -> dict[str, Any]:
    row = {
        "problem": name, "backend": backend, "alg": alg, "rtol": float(rtol), "atol": float(atol),
        "error": _error(run["y"], ref) if run["success"] else float("inf"),
        "error_per_state": _error_per_state(run["y"], ref) if run["success"] else float("inf"),
        "wall_s": float(wall), "solve_s": float(run.get("runtime_s", wall)),
        "nf": int(run.get("nf", 0)), "n_steps": int(run.get("n_steps", 0)),
        "success": bool(run["success"]), "n_states": prob.n_states,
    }
    if prob.invariant is not None:
        row["invariant_drift"] = float(np.max(np.abs(prob.invariant(state_matrix(run["y"])))))
    return row
