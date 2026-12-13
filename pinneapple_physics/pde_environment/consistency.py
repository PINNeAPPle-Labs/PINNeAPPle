"""The check that runs *before* a problem is executed, and refuses one that cannot be solved.

A ``ProblemSpec`` is a frozen dataclass, so it can be built with anything inside it: a field the PDE
residuals never mention, a boundary condition attached to a field that does not exist, an initial
condition on a problem with no time axis, a domain bound on an axis that is not a coordinate. None
of those are caught at construction, and by the time they surface the user is reading a stack trace
from inside a compiler or, worse, looking at a training run that converged to a wrong answer because
half the boundary was never applied.

This module answers one question — *is this case solvable as written?* — before anything expensive
starts, and it separates the two answers a reviewer needs:

``error``
    the specification contradicts itself, and a solve would either crash or silently solve a
    different problem than the one written down.
``warning``
    the specification is legal but something is probably not what the author meant (a PDE kind the
    family registry does not know, a boundary condition with a non-positive weight, a time
    coordinate with no initial condition).

A warning never blocks. An error always does: :func:`require_consistent` raises
:class:`InconsistentProblem` carrying every finding, so a caller sees all of them at once instead of
fixing one per run.

What this module deliberately does **not** do is re-decide what the compiler knows. It cannot say
whether a given ``pde.kind`` is implementable — the compiler dispatches it and is the authority — so
the kind is not checked at all: the one cheap list available here knows a much smaller set than the
compiler does, and warning "unregistered kind" fired on 65 of the 76 shipped presets. Every rule
here is about the spec's own internal consistency, which is the part that can be settled without
running anything.

    from pinneapple_physics.pde_environment.consistency import check, require_consistent

    findings = check(spec)                  # every finding, errors first
    require_consistent(spec)                # raises InconsistentProblem if any finding is an error

The strongest evidence that the rules are right is that every preset the library ships passes them:
``tests/test_problem_consistency.py`` runs :func:`check` over the whole preset catalogue and requires
zero errors, so a new rule that is too strict fails there and not in a user's first solve.
"""
from __future__ import annotations

from dataclasses import dataclass

ERROR = "error"
WARNING = "warning"

#: Condition kinds the compiler recognises (``pinn_solver.compiler.compile``). ``data`` is the
#: supervised constraint; the other five are the physics ones.
CONDITION_KINDS = frozenset({"dirichlet", "neumann", "robin", "interface", "initial", "data"})

#: ``interface`` is the one condition whose ``fields`` are *two* names, one per side.
_TWO_FIELD_KINDS = frozenset({"interface"})

#: ``dim`` counts *spatial* dimensions; time is a coordinate, not a dimension of the problem. The
#: coordinate that carries time is not always called ``t`` — Black-Scholes runs in ``tau`` — so the
#: set is a hint for the rules below and nothing more.
_TEMPORAL_COORD_NAMES = frozenset({"t", "tau", "time"})


def _spatial(coords) -> tuple[str, ...]:
    return tuple(c for c in coords if c not in _TEMPORAL_COORD_NAMES)


def _has_temporal(coords) -> bool:
    return any(c in _TEMPORAL_COORD_NAMES for c in coords)


@dataclass(frozen=True)
class Finding:
    """One reason a specification is wrong, or looks wrong.

    ``code`` is stable and can be asserted on; ``where`` names the part of the spec so the message
    can be short without being vague.
    """

    code: str
    message: str
    severity: str = ERROR
    where: str = ""

    @property
    def is_error(self) -> bool:
        return self.severity == ERROR

    def __str__(self) -> str:
        location = f" [{self.where}]" if self.where else ""
        return f"{self.severity}: {self.message}{location}"


class InconsistentProblem(ValueError):
    """Raised by :func:`require_consistent`; carries every finding, errors and warnings alike."""

    def __init__(self, findings: list[Finding], name: str = ""):
        self.findings = list(findings)
        self.errors = [f for f in self.findings if f.is_error]
        self.warnings = [f for f in self.findings if not f.is_error]
        subject = f"{name!r}: " if name else ""
        body = "; ".join(str(f) for f in self.errors)
        super().__init__(f"{subject}{len(self.errors)} problem(s) that stop the solve -- {body}")


def check(spec) -> list[Finding]:  # noqa: C901 - one flat pass per rule reads better than a dispatch table
    """Every way this specification contradicts itself or looks unintended. Errors first."""
    findings: list[Finding] = []

    def error(code: str, message: str, where: str = "") -> None:
        findings.append(Finding(code, message, ERROR, where))

    def warn(code: str, message: str, where: str = "") -> None:
        findings.append(Finding(code, message, WARNING, where))

    coords = tuple(spec.coords)
    fields = tuple(spec.fields)
    coord_set, field_set = set(coords), set(fields)

    # --- the coordinate frame -------------------------------------------------
    spatial = _spatial(coords)
    if spec.dim and spec.dim != len(spatial):
        error("dim-vs-coords",
              f"dim is {spec.dim} (spatial) but {len(spatial)} spatial coordinate(s) are declared "
              f"({', '.join(spatial) or 'none'}; all coordinates: {', '.join(coords)})",
              "dim")
    if len(coord_set) != len(coords):
        error("duplicate-coord", f"a coordinate is declared twice: {', '.join(coords)}", "coords")

    for axis, (lo, hi) in spec.domain_bounds.items():
        if axis not in coord_set:
            error("bound-on-unknown-axis",
                  f"domain_bounds names {axis!r}, which is not a coordinate ({', '.join(coords)})",
                  "domain_bounds")
        if lo >= hi:
            error("empty-domain-bound",
                  f"domain_bounds[{axis!r}] is [{lo}, {hi}]: an axis with no extent", "domain_bounds")

    # --- the PDE describes fields that exist ----------------------------------
    pde = spec.pde
    unknown_in_pde = [f for f in pde.fields if f not in field_set]
    if unknown_in_pde:
        error("pde-unknown-field",
              f"the PDE {pde.kind!r} involves {', '.join(map(repr, unknown_in_pde))}, "
              f"not among the declared fields ({', '.join(fields)})", "pde.fields")
    unknown_in_pde_coords = [c for c in pde.coords if c not in coord_set]
    if unknown_in_pde_coords:
        error("pde-unknown-coord",
              f"the PDE {pde.kind!r} is written over {', '.join(map(repr, unknown_in_pde_coords))}, "
              f"not among the declared coordinates ({', '.join(coords)})", "pde.coords")

    # The PDE *kind* is deliberately not checked. The compiler dispatches it and is the authority,
    # and the only cheap list available here -- the family registry in `capabilities` -- knows a
    # different, much smaller set: warning "kind not registered" fired on 65 of the 76 shipped
    # presets. A warning that fires on almost every valid input is noise, and noise is how a real
    # warning gets ignored. A typo in the kind surfaces when the compiler refuses to dispatch it.

    # --- conditions attach to things that exist -------------------------------
    seen_names: dict[str, int] = {}
    for condition in spec.conditions:
        seen_names[condition.name] = seen_names.get(condition.name, 0) + 1
        where = f"condition {condition.name!r}"

        if condition.kind not in CONDITION_KINDS:
            error("unknown-condition-kind",
                  f"{condition.kind!r} is not one of {', '.join(sorted(CONDITION_KINDS))}", where)

        named = tuple(condition.fields)
        # A condition may name something that is not a model output: a Neumann condition on a
        # channel names the flux `q_heat`, a convecting wall names `h` and `T_ref`. The compiler
        # resolves those from the PDE parameters, so "not a declared field" is a hint, not a
        # contradiction -- `cpu_heatsink_thermal` ships exactly this way.
        resolvable = set()  # names the condition itself introduces are never "declared"
        if condition.traction_map:
            resolvable |= set(condition.traction_map.values())
            resolvable |= set(condition.traction_map)
        unknown = [f for f in named if f not in field_set and f not in resolvable]
        if unknown:
            warn("condition-field-not-declared",
                 f"names {', '.join(map(repr, unknown))}, which is not a declared field "
                 f"({', '.join(fields)}): a flux, a coefficient or a reference value the compiler "
                 f"resolves from the PDE parameters, or a typo", where)

        if condition.kind in _TWO_FIELD_KINDS and len(named) != 2:
            error("interface-needs-two-fields",
                  f"an interface condition names exactly the two fields on either side; it names "
                  f"{len(named)} ({', '.join(map(repr, named))})", where)

        if condition.kind == "initial" and not _has_temporal(coords):
            # A hint, not a verdict: the temporal coordinate is not always named t (Black-Scholes
            # runs in tau), so a spec with an unusually named axis is legal and must not be refused.
            warn("initial-without-recognised-time",
                 f"an initial condition is declared but no coordinate looks temporal "
                 f"({', '.join(coords)}); if one of them is time, name it t/tau/time, and if none "
                 f"is, the condition applies at no point", where)

        if condition.selector_type == "tag" and not condition.selector:
            error("tag-without-selector",
                  "selector_type is 'tag' but no tag was given, so the condition applies nowhere",
                  where)

        if condition.weight is not None and not condition.weight > 0:
            warn("non-positive-weight",
                 f"weight is {condition.weight}: the condition contributes nothing to the loss", where)

        if condition.kind == "neumann" and condition.order > 1 and not condition.deriv_coord:
            error("high-order-derivative-without-coordinate",
                  f"a Neumann condition of order {condition.order} must name deriv_coord", where)

    duplicated = sorted(name for name, count in seen_names.items() if count > 1)
    if duplicated:
        error("duplicate-condition-name",
              f"more than one condition is named {', '.join(map(repr, duplicated))}; a report or a "
              f"toggle by name would be ambiguous", "conditions")

    # --- fields the PDE solves for with no condition ---------------------------
    # This is a warning and not an error because a *system* does not need a boundary condition per
    # variable: `axial_compressor_cascade_2d` solves compressible Euler for rho, u, v, p and T and
    # constrains four of them -- p is fixed by the system and the outlet. Requiring one condition per
    # solved field would flag seventeen of the shipped presets, which is evidence about the rule, not
    # about the presets. Deciding under-determination properly is a rank/identifiability question,
    # and it is recorded as still open in docs/program/status.json.
    constrained: set[str] = set()
    for condition in spec.conditions:
        constrained.update(condition.fields)
        if condition.traction_map:
            constrained.update(condition.traction_map.values())

    solved = set(pde.fields)
    unconstrained = sorted(f for f in solved if f not in constrained)
    if unconstrained:
        warn("solved-but-unconstrained",
             f"{', '.join(map(repr, unconstrained))} is solved for by the PDE and no condition names "
             f"it; legal for a coupled system where the equations close the variable, wrong if the "
             f"author meant to constrain it -- only a rank check can tell the two apart", "fields")

    untouched = sorted(f for f in fields if f not in constrained and f not in solved)
    if untouched:
        warn("unused-field",
             f"{', '.join(map(repr, untouched))} appears in no condition and in no PDE term: either a "
             f"derived output computed after the solve, or a typo -- ProblemSpec has no way to say "
             f"which", "fields")
    if fields and not spec.conditions:
        warn("no-conditions",
             "no condition is declared: a pure PDE-residual problem has a family of solutions, so "
             "the result is one of them, not the one meant", "conditions")
    if _has_temporal(coords) and not any(c.kind == "initial" for c in spec.conditions):
        warn("no-initial-condition",
             "the problem has a time coordinate but no initial condition", "conditions")

    # --- the sampling budget ---------------------------------------------------
    for name, count in spec.sample_defaults.items():
        if count < 0:
            error("negative-sample-count",
                  f"sample_defaults[{name!r}] is {count}", "sample_defaults")

    findings.sort(key=lambda f: (not f.is_error, f.code))
    return findings


def require_consistent(spec, *, allow_warnings: bool = True):
    """Raise :class:`InconsistentProblem` unless the spec has no error.

    Returns the warnings, so a caller can log them without repeating the check.
    """
    findings = check(spec)
    errors = [f for f in findings if f.is_error]
    warnings = [f for f in findings if not f.is_error]
    if errors or (warnings and not allow_warnings):
        raise InconsistentProblem(findings, name=getattr(spec, "name", ""))
    return warnings
