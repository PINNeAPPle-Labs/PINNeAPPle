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

Two further constraints were added once the first version was in use, because ranking on documented scope
alone answers a narrower question than it appears to:

- **the case, not only the equation.** ``_CLASSICAL_SOLVER_SCOPE`` matches ``pde.kind`` and ``dim``, and a
  family can document a kind while refusing the case: ``fdm3d`` says "Dirichlet zero on all 6 faces" and
  refuses any other wall by name. :data:`REQUIREMENTS` records what each family's own citation says it needs,
  and a family that fails one is dropped *before* the ranking — not caveated after it.
- **the record, not only the documentation.** :func:`evidence_table` reads
  ``pinneapple_catalog/method_status.json``, the one authority here allowed to call a method validated, and
  maps each family to the methods in its module. A family recorded as ``untested`` is demoted below every
  family with any record; a family no method cites is reported as ``unrecorded`` rather than as verified.
  The evidence travels in :attr:`Selection.evidence` and in the notes, so a caller is never told a family
  was validated when nothing here claims it was exercised.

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

from collections.abc import Callable
from dataclasses import dataclass, field


#: The question "is this family's backend here?" is answered by the backend, not re-derived here. Each solver module
#: already knows the places its binary can live -- CalculiX in ``$PINNEAPPLE_CCX``, ``PATH`` and a local
#: ``~/ccx-env``, SU2 in ``$SU2_RUN``, Elmer in ``$ELMER_HOME``, OpenFOAM in an install that has to be sourced -- and
#: a second search on ``PATH`` only disagreed with it: ``available()`` reported ``calculix: False`` on a machine whose
#: runner executes ``~/ccx-env/bin/ccx``, so a selection dropped a family this machine can run. The functions below
#: call the same probe the runner calls, so the two cannot answer differently about one machine. They are imported
#: lazily because they pull in the solver package.
def _probe_calculix() -> bool:
    from pinneapple_simulation.external_solvers.calculix.runner import ccx_executable
    return ccx_executable() is not None


def _probe_openfoam() -> bool:
    from pinneapple_simulation.cfd_validation.foam import command
    return command("simpleFoam") is not None


def _probe_su2() -> bool:
    from pinneapple_simulation.external_solvers.su2 import find_binary
    return find_binary() is not None


def _probe_elmer() -> bool:
    from pinneapple_simulation.external_solvers.elmer import find_binary
    return find_binary() is not None


#: One probe per family whose backend ships one. A family that gets added here without a probe would be reported
#: absent by default, which is the safe direction: nothing is offered that was not measured.
_PROBES: dict[str, Callable[[], bool]] = {
    "openfoam": _probe_openfoam,
    "calculix": _probe_calculix,
    "su2": _probe_su2,
    "elmer": _probe_elmer,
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
    #: ``(family, status)`` for every family that was a candidate, so the caller sees the evidence behind the pick.
    evidence: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    #: ``(family, reason)`` for every family that was dropped before the ranking, and why.
    excluded: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def available() -> dict[str, bool]:
    """Which backends this machine has, measured. A missing binary is ``False``, not an exception.

    Each external family is asked through the probe its own backend uses (``ccx_executable``, ``foam.command``,
    ``su2.find_binary``, ``elmer.find_binary``), so this answer and the runner's cannot disagree: a ``ccx`` that
    lives in ``~/ccx-env/bin`` and is not on ``PATH`` is a yes here because it is a yes there.
    """
    found: dict[str, bool] = {}
    for family, probe in _PROBES.items():
        try:
            found[family] = bool(probe())
        except Exception:          # a probe that raised has not found the solver: an answer, not a traceback
            found[family] = False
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


#: What a family needs from a specification before it is even a candidate. The orchestrator matches on
#: ``pde.kind`` and ``dim`` only, which is a claim about the equation and not about the case: ``fdm3d``
#: documents "Dirichlet zero on all 6 faces" and refuses any other wall by name, so a spec with a hot inlet is
#: not a case it can take however well the kind matches. Each requirement below is sourced from the family's
#: own citation in ``_CLASSICAL_SOLVER_SCOPE``, and a family that fails one is dropped *before* the ranking
#: rather than caveated after it — a caveat the caller may not read is how a confident answer gets produced for
#: a problem nothing can run. Nothing is listed here that its citation does not say.
REQUIREMENTS: dict[str, tuple[str, ...]] = {
    # "takes the box domain and the clamped/loaded faces by name"
    "solid_fem": ("box",),
    # "boundary 'Dirichlet zero on all 6 faces' ... refuses any wall condition other than zero by name"
    "fdm3d": ("box", "zero_walls"),
    # "the two ends held at a temperature constant in time ... refuses a time-dependent end value by name"
    "heat1d_fdm": ("box", "steady_end"),
    # "1-D elliptic problems on a line", three-point differences on a grid
    "elliptic1d_fdm": ("box",),
    # "3-D elliptic problems on a structured grid"
    "elliptic3d_fdm": ("box",),
    # "every wall held at zero"
    "wave2d_fdm": ("box", "zero_walls"),
    # "on a box with every wall held at zero"
    "wave3d_fdm": ("box", "zero_walls"),
    # "u = 0 on the boundary"
    "darcy2d_fvm": ("box", "zero_walls"),
}

#: How much is known about a family's accuracy, worst last. ``unrecorded`` is not a compliment: it means the
#: catalog cites no method in that family's module, so nothing in this repository claims it was ever exercised.
EVIDENCE_ORDER: tuple[str, ...] = ("validated", "tested", "unrecorded", "untested")

#: The module each family is implemented in, so its catalog methods can be found. ``wave3d_fdm`` shares
#: ``fdm3d.py`` with ``fdm3d`` because that is where ``ElasticWave3D`` lives.
_MODULES: dict[str, str] = {
    "solid_fem": "solid_fem.py",
    "fdm3d": "fdm3d.py",
    "wave3d_fdm": "fdm3d.py",
    "heat1d_fdm": "heat1d.py",
    "elliptic1d_fdm": "elliptic1d.py",
    "elliptic3d_fdm": "elliptic3d.py",
    "reaction_diffusion_nd": "reaction_diffusion.py",
    "reaction_diffusion1d": "reaction_diffusion.py",
    "wave2d_fdm": "wave2d.py",
    "darcy2d_fvm": "darcy.py",
    "burgers3d_spectral": "burgers3d.py",
    "fem": "fem.py",
    "fdm": "fdm.py",
    "fvm": "fvm.py",
    "lbm": "lbm.py",
    "fenics": "fenics_bridge.py",
    "openfoam": "openfoam_bridge.py",
}


@dataclass(frozen=True)
class Evidence:
    """What the catalog records about a family's accuracy, and where that record comes from."""

    family: str
    status: str
    methods: tuple[str, ...] = ()
    source: str = ""

    @property
    def rank(self) -> int:
        return EVIDENCE_ORDER.index(self.status) if self.status in EVIDENCE_ORDER else len(EVIDENCE_ORDER)

    def describe(self) -> str:
        if self.status == "unrecorded":
            return f"{self.family}: no catalog method cites {_MODULES.get(self.family, 'its module')}, so nothing here claims it was exercised"
        return f"{self.family}: {self.status} ({', '.join(self.methods)})"


def _catalog_root():
    from pathlib import Path

    return Path(__file__).resolve().parent.parent / "pinneapple_catalog"


def evidence_table() -> dict[str, Evidence]:
    """Read ``pinneapple_catalog/method_status.json`` and map each family to the methods in its module.

    The status file is the one authority in this repository allowed to say a method was validated, and it is
    built by ``scripts/build_method_status.py`` from the test suites. A family whose module no method cites is
    reported as ``unrecorded`` — not as validated, and not as absent.
    """
    import json

    root = _catalog_root()
    try:
        from pinneapple_catalog.methods import METHODS

        status = json.loads((root / "method_status.json").read_text(encoding="utf-8"))["methods"]
    except Exception as error:  # the catalog is data; its absence is reportable, not fatal
        return {family: Evidence(family, "unrecorded", source=f"catalog unreadable: {type(error).__name__}")
                for family in _MODULES}

    table: dict[str, Evidence] = {}
    for family, module in _MODULES.items():
        found = [m for m in METHODS if any(str(code).endswith(f"numerical_solvers/{module}") for code in m.code)]
        if not found:
            table[family] = Evidence(family, "unrecorded", source=f"no catalog method cites {module}")
            continue
        states = [status.get(m.id, {}).get("status", "untested") for m in found]
        worst = max(states, key=lambda s: EVIDENCE_ORDER.index(s) if s in EVIDENCE_ORDER else len(EVIDENCE_ORDER))
        table[family] = Evidence(family, worst, tuple(m.id for m in found), "pinneapple_catalog/method_status.json")
    return table


def _sample_point(spec):
    """One interior point, over every coordinate the spec names — ``t`` included, so a time index lines up."""
    import numpy as np

    bounds = getattr(spec, "domain_bounds", None) or {}
    coords = list(getattr(spec, "coords", ()) or ())
    point = []
    for axis in coords:
        lo, hi = bounds.get(axis, (0.0, 1.0))
        point.append(0.5 * (float(lo) + float(hi)))
    while len(point) < int(getattr(spec, "dim", 1) or 1):
        point.append(0.5)
    return np.asarray([point], dtype=float)


def _values(condition, spec):
    """The condition's own value at one interior point, or ``None`` when it cannot be evaluated."""
    import numpy as np

    fn = getattr(condition, "value_fn", None)
    if fn is None:
        return None
    try:
        out = np.asarray(fn(_sample_point(spec), {"tag_masks": {}, "params": getattr(spec.pde, "params", {})}),
                         dtype=float)
    except Exception:
        return None
    return out.reshape(-1)


def _dirichlet(spec):
    return [c for c in getattr(spec, "conditions", ()) or () if str(getattr(c, "kind", "")).lower() == "dirichlet"]


def _check(requirement: str, spec) -> str | None:
    """Why ``spec`` does not meet ``requirement``, or ``None`` when it does (or when it cannot be decided)."""
    if requirement == "box":
        bounds = getattr(spec, "domain_bounds", None) or {}
        coords = list(getattr(spec, "coords", ()) or ())[: int(getattr(spec, "dim", 1) or 1)]
        missing = [axis for axis in coords if axis not in bounds]
        if missing:
            return f"assembles on a box, and the specification gives no bounds for {', '.join(missing)}"
        return None
    if requirement == "zero_walls":
        for condition in _dirichlet(spec):
            values = _values(condition, spec)
            if values is None:
                continue
            worst = float(abs(values).max()) if values.size else 0.0
            if worst > 1e-12:
                return (f"holds every wall at zero and refuses any other wall by name, and condition "
                        f"'{getattr(condition, 'name', '?')}' asks for {worst:.3g}")
        return None
    if requirement == "steady_end":
        for condition in _dirichlet(spec):
            if getattr(condition, "value_fn", None) is not None and _time_dependent(condition, spec):
                return (f"refuses a boundary value that changes in time, and condition "
                        f"'{getattr(condition, 'name', '?')}' is time-dependent")
        return None
    return None


def _kind_matches(family: str, spec) -> bool:
    """Whether the family's documented scope covers the spec's kind and dim, ignoring availability.

    Used only to keep the notes readable: a family that the kind already rules out is not worth reporting as
    "not offered" for a second reason.
    """
    from pinneapple_analysis.verification.solver_orchestration import _CLASSICAL_SOLVER_SCOPE

    scope = _CLASSICAL_SOLVER_SCOPE.get(family)
    if scope is None:
        return False
    kind = str(getattr(getattr(spec, "pde", None), "kind", "")).lower().replace("-", "_").replace(" ", "_")
    if not any(sub in kind for sub in scope["kind_substrings"]):
        return False
    if any(sub in kind for sub in scope.get("not_kind_substrings", ())):
        return False
    dims = scope["dims"]
    dim = int(getattr(spec, "dim", 2))
    if isinstance(dims, set):
        return dim in dims
    return any(sub in kind for sub in dims.get(dim, []))


def _time_dependent(condition, spec) -> bool:
    """Whether a condition's value changes with time, decided by evaluating it at two times."""
    import numpy as np

    fn = getattr(condition, "value_fn", None)
    if fn is None:
        return False
    coords = list(getattr(spec, "coords", ()) or ())
    time_axis = [i for i, axis in enumerate(coords) if str(axis).lower() in ("t", "time")]
    if not time_axis:
        return False
    base = _sample_point(spec)
    later = base.copy()
    later[0, time_axis[0]] += 1.0
    try:
        first = np.asarray(fn(base, {"tag_masks": {}, "params": getattr(spec.pde, "params", {})}), dtype=float)
        second = np.asarray(fn(later, {"tag_masks": {}, "params": getattr(spec.pde, "params", {})}), dtype=float)
    except Exception:
        return False
    return not np.allclose(first, second, rtol=0.0, atol=1e-12)


def _unmet(spec) -> dict[str, str]:
    """Every family the specification rules out, with the reason, computed before anything is ranked."""
    return {family: reason for family in REQUIREMENTS
            if (reason := _check_all(REQUIREMENTS[family], spec)) is not None}


def _check_all(requirements: tuple[str, ...], spec) -> str | None:
    for requirement in requirements:
        reason = _check(requirement, spec)
        if reason is not None:
            return reason
    return None


def _without(catalog: dict, family: str) -> dict:
    """A copy of the catalog in which ``family`` is not runnable, so the orchestrator cannot offer it."""
    copy = dict(catalog)
    if family in ("openfoam", "fenics"):
        copy[family] = {**dict(catalog.get(family) or {}), "available": False}
    else:
        entry = dict(catalog.get("numerical_solvers") or {})
        names = [n for n in entry.get("registered_names", []) if n != family]
        entry["registered_names"] = names
        copy["numerical_solvers"] = entry
    return copy


def select(spec, *, catalog: dict | None = None, evidence: dict[str, Evidence] | None = None) -> Selection:
    """Refuse an unsolvable specification, otherwise rank the solvers this machine can run.

    Two constraints run before the ranking and one after it. Before: the specification must be consistent, and
    a family whose documented requirement the specification does not meet is not offered at all. After: a
    family whose recorded evidence is ``untested`` is demoted below every family with any record, because an
    untested method is a measured statement that nothing here exercises it.
    """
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

        base = dict(catalog) if catalog is not None else _catalog()
    except Exception as error:
        return Selection(status="refused",
                         refusals=(f"{type(error).__name__}: {error}",),
                         rationale="the solver catalogue could not be consulted")

    table = evidence if evidence is not None else evidence_table()
    excluded: dict[str, str] = dict(_unmet(spec))
    working = dict(base)
    for family in excluded:
        working = _without(working, family)

    recommendation = None
    for _ in range(len(REQUIREMENTS) + 1):
        try:
            recommendation = select_solver_family(spec, catalog=working)
        except Exception as error:
            return Selection(status="refused", refusals=(f"{type(error).__name__}: {error}",),
                             rationale="the solver catalogue could not be consulted",
                             excluded=tuple(sorted(excluded.items())))
        chosen = getattr(recommendation, "recommended_family", None)
        if chosen is None or chosen not in table or table[chosen].status != "untested":
            break
        excluded[chosen] = "its catalog methods are recorded as untested, so nothing here exercises it"
        working = _without(working, chosen)
        recommendation = None

    if recommendation is None:
        return Selection(status="refused", refusals=("every candidate was ruled out before the ranking",),
                         rationale="nothing that this machine can run also meets what the specification asks for",
                         excluded=tuple(sorted(excluded.items())))

    chosen = getattr(recommendation, "recommended_family", None)
    candidates = tuple(f for f in ((chosen,) + tuple(getattr(recommendation, "fallback_families", ()) or ()))
                       if f and f not in excluded) if chosen else ()
    rationale = getattr(recommendation, "reasoning", "") or ""
    caveats = tuple(getattr(recommendation, "caveats", ()) or ())
    seen = tuple((f, table[f].status) for f in candidates if f in table)

    if chosen is None:
        return Selection(
            status="refused",
            candidates=candidates,
            refusals=("no installed solver family matches this equation family",),
            rationale=rationale or "nothing available takes this problem",
            notes=tuple(f"{name}: {'available' if ok else 'absent'}" for name, ok in sorted(available().items())),
            evidence=seen,
            excluded=tuple(sorted(excluded.items())),
        )

    notes = list(caveats)
    if chosen in table:
        notes.append(f"recorded evidence — {table[chosen].describe()}")
    absent = [name for name, ok in sorted(available().items()) if not ok and not name.startswith("_")]
    if absent:
        notes.append(f"absent on this machine: {', '.join(absent)}")
    for family, reason in sorted(excluded.items()):
        if _kind_matches(family, spec):
            notes.append(f"not offered: {family} — {reason}")
    return Selection(
        status="ok",
        chosen=str(chosen),
        candidates=candidates,
        rationale=rationale or f"{chosen} is the highest-ranked family whose backend is installed",
        notes=tuple(notes),
        evidence=seen,
        excluded=tuple(sorted(excluded.items())),
    )


def _catalog() -> dict:
    from pinneapple_analysis.verification.solver_orchestration import list_available_solver_families

    return list_available_solver_families()

