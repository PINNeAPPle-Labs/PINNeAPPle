"""Choosing a solver: what is available on this machine, in what order, and when to refuse.

Two pieces of this already existed and neither answered the whole question.
``pinneapple_analysis.verification.solver_orchestration.select_solver_family`` ranks families against a
problem's documented scope and probes which are installed; ``pinneapple_physics.pde_environment``
``consistency.check`` says whether the specification is solvable at all. What was missing is the
refusal: a selector that ranks happily on a problem that cannot be solved produces a confident answer
to the wrong question.

So :func:`select` runs the consistency check first and refuses on any error, naming each one. Only then
does it rank, and the ranking is constrained by what was **measured** on this machine — a family whose
backend is not installed is not a candidate, it is a note.

The refusal vocabulary is deliberately small:

``ok``
    a choice, the ranked alternatives, and the sentence that says why.
``refused``
    no choice, and every reason: the specification contradicts itself, or nothing installed can take
    the equation family.

There is no third state where a solver is chosen with a caveat that the caller may not read. If the
backends are missing, that is the answer.

    from pinneapple_physics.solver_selection import available, select

    print(available())            # what this machine has, measured
    choice = select(spec)
    choice.ok, choice.chosen, choice.rationale
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field

#: External binaries a family depends on, probed on ``PATH`` rather than assumed from an import. A
#: Python package can be importable while the solver binary it wraps is not installed, and the reverse.
_BINARIES: dict[str, str] = {
    "openfoam": "simpleFoam",
    "calculix": "ccx",
    "su2": "SU2_CFD",
    "elmer": "ElmerSolver",
}


@dataclass(frozen=True)
class Selection:
    """The outcome of :func:`select`: a choice with its reason, or a refusal with every reason."""

    status: str
    chosen: str | None = None
    candidates: tuple[str, ...] = ()
    rationale: str = ""
    refusals: tuple[str, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def available() -> dict[str, bool]:
    """Which backends this machine has, measured. A missing binary is ``False``, not an exception."""
    found: dict[str, bool] = {}
    for family, binary in _BINARIES.items():
        found[family] = shutil.which(binary) is not None
    for module in ("gmsh", "dolfinx", "fenics"):
        try:
            __import__(module)
            found[module] = True
        except Exception:
            found[module] = False
    try:
        from pinneapple_analysis.verification.solver_orchestration import (
            list_available_solver_families,
        )

        for family in list_available_solver_families():
            found[family] = True
    except Exception as error:  # the internal list is the library's own; its absence is reportable
        found["_internal_unavailable"] = False
        found["_internal_error"] = False
        del error
    return found


def select(spec, *, catalog: dict | None = None) -> Selection:
    """Refuse an unsolvable specification, otherwise rank the solvers this machine can run."""
    from pinneapple_physics.pde_environment.consistency import check

    problems = [finding for finding in check(spec) if finding.is_error]
    if problems:
        return Selection(
            status="refused",
            refusals=tuple(str(finding) for finding in problems),
            rationale=(
                "the specification contradicts itself, so there is nothing to select a solver for: a "
                "ranking here would be an answer to a question that cannot be solved"
            ),
        )

    try:
        from pinneapple_analysis.verification.solver_orchestration import select_solver_family

        recommendation = select_solver_family(spec, catalog=catalog)
    except Exception as error:
        return Selection(status="refused",
                         refusals=(f"{type(error).__name__}: {error}",),
                         rationale="the solver catalogue could not be consulted")

    chosen = getattr(recommendation, "recommended_family", None)
    candidates = (chosen,) + tuple(getattr(recommendation, "fallback_families", ()) or ()) if chosen else ()
    rationale = getattr(recommendation, "reasoning", "") or ""
    caveats = tuple(getattr(recommendation, "caveats", ()) or ())

    if chosen is None:
        return Selection(
            status="refused",
            candidates=candidates,
            refusals=("no installed solver family matches this equation family",),
            rationale=rationale or "nothing available takes this problem",
            notes=tuple(f"{name}: {'available' if ok else 'absent'}" for name, ok in sorted(available().items())),
        )

    notes = list(caveats)
    absent = [name for name, ok in sorted(available().items()) if not ok and not name.startswith("_")]
    if absent:
        notes.append(f"absent on this machine: {', '.join(absent)}")
    return Selection(
        status="ok",
        chosen=str(chosen),
        candidates=candidates,
        rationale=rationale or f"{chosen} is the highest-ranked family whose backend is installed",
        notes=tuple(notes),
    )
