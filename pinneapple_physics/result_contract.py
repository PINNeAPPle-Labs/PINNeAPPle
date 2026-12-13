"""What every solver result carries, whatever produced it.

``pp.solve`` dispatches to a classical solver, a PINN, an analytic reference or an external tool, and
each of those grew its own result object. They converged on the same shape by accident rather than by
contract, which means a caller writing ``solution.predict_fn`` works until the day it does not, and
nobody can say which attributes are promised.

The shape they converged on is worth stating precisely, because it is not the obvious one: a
:class:`pinneapple_physics.solving.Solution` is **a callable plus the problem it solves**, not a
dictionary of fields. That is what lets ``pp.compare`` put a finite-element answer and a neural one on
the same points and compute the same metric — the shared thing is ``predict_fn``, not a field map.

:data:`CONTRACT` is the promise and :func:`check` reports which parts a given solution is missing. It
is deliberately a *check* and not a base class: making every solver inherit from one would be a
refactor of the whole solver layer, and the value here is knowing whether the promise holds, not
enforcing it by inheritance.

    from pinneapple_physics.result_contract import check, describe

    assert check(pp.solve(problem, "fem"))["missing"] == []
    print(describe(pp.solve(problem, "analytic")))

An attribute that is present but empty is reported separately from one that is absent: a solution with
``info == {}`` has a different violation from one that never had the attribute, and collapsing the two
would hide the more common failure.
"""
from __future__ import annotations

#: attribute -> what it is for. Every solver result is expected to carry all of these.
CONTRACT: dict[str, str] = {
    "predict_fn": "the callable that evaluates the solution at points -- what makes two methods comparable",
    "problem": "the problem it solved, so the result can be re-checked against its own specification",
    "method": "which method produced this, so a comparison can name it",
    "kind": "the family of method: analytic, numerical, neural or external",
    "info": "the metadata a reader needs: settings, geometry, convergence",
}

#: attributes expected when the method has them; their absence is not a violation.
OPTIONAL: dict[str, str] = {
    "grid": "the sampling grid, for a solution defined on one",
    "coords": "the coordinate arrays, when the solution carries them",
    "wall_time_s": "the measured cost, when the method timed itself",
    "history": "the training or iteration history, when the method has one",
    "model": "the trained network, when the method produced one",
}

#: the attributes whose emptiness is a violation rather than a legitimate absence.
_MUST_NOT_BE_EMPTY = ("info",)


def check(solution) -> dict[str, list[str]]:
    """``{"missing": [...], "empty": [...]}`` for one solution against :data:`CONTRACT`."""
    missing = [name for name in CONTRACT if not hasattr(solution, name)]
    empty = [
        name
        for name in _MUST_NOT_BE_EMPTY
        if hasattr(solution, name) and not getattr(solution, name)
    ]
    return {"missing": missing, "empty": empty}


def satisfied(solution) -> bool:
    """True when nothing in the contract is missing or empty."""
    report = check(solution)
    return not report["missing"] and not report["empty"]


def describe(solution) -> str:
    """One sentence: what produced this, and whether it keeps the contract."""
    report = check(solution)
    method = getattr(solution, "method", None) or getattr(solution, "kind", None) or "unknown method"
    if satisfied(solution):
        return f"{method}: carries every attribute the result contract names."
    parts = []
    if report["missing"]:
        parts.append("missing " + ", ".join(report["missing"]))
    if report["empty"]:
        parts.append("empty " + ", ".join(report["empty"]))
    return f"{method}: {'; '.join(parts)}."
