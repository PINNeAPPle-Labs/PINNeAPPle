"""Which fields a specification actually determines, decided structurally instead of guessed.

``consistency.check`` warns when a field the PDE solves for has no condition of its own. That warning fires
on 17 of the 76 shipped presets, and every one of them is a false alarm for the same reason: in a coupled
system a variable is closed *through the system*, not by a condition that names it. Pressure in an
incompressible solve has no boundary condition and is still determined, because the velocity field it is
coupled to is.

So the question is not "does this field have a condition" but "is this field connected, through the coupling
the PDE declares, to a field that does". That is a reachability question over a graph, and it has an exact
answer:

* fields that appear in the same PDE term are **coupled** — the term solves them together;
* an ``interface`` condition couples the two fields it names;
* a field is **determined** if it is named by a condition, or if it is coupled to a determined field.

A connected component with no condition anywhere in it is genuinely under-determined, and that is an error:
the solve has a free constant or a free field and will return one of infinitely many answers. A component
with one condition and several fields is determined structurally — whether the *count* is enough is the
compiler's business, and this module does not pretend to know it.

    from pinneapple_physics.pde_environment.identifiability import analyse, require_identifiable

    report = analyse(spec)
    report.well_posed            # True when every component has a condition
    report.undetermined          # the fields nothing determines, which is the list to act on
    require_identifiable(spec)   # raises UnderDetermined, carrying the report

The evidence that the rule is right is the same as for the consistency pass: every preset the library ships
is well posed under it, and ``tests/test_identifiability.py`` requires that.

What this check is **not**, stated plainly because the difference matters: it is not a rank test. It cannot
say whether a component has *enough* conditions — that needs the discretised operator, and the compiler owns
it. What it can say is that a component has *none*, and that a field the problem declares is an output rather
than an unknown. Because ``PhysicalProblem.validate`` already rejects a condition naming a field that does
not exist, the pass in front of ``solve`` will rarely fire; it is there because a ``ProblemSpec`` can also
be handed to ``solve`` directly, and because a check that only runs when someone remembers to call it is not
a precondition.
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: Condition kinds that constrain a field directly. ``interface`` is handled separately because it names
#: two fields and couples them as well as constraining them.
_CONSTRAINING = frozenset({"dirichlet", "neumann", "robin", "initial", "data"})


class UnderDetermined(ValueError):
    """The specification leaves a field free, so a solve would return one of infinitely many answers."""

    def __init__(self, report: Identifiability) -> None:
        self.report = report
        super().__init__(
            "the specification is under-determined: "
            + "; ".join(c.reason for c in report.components if not c.determined)
        )


@dataclass(frozen=True)
class Component:
    """One connected group of coupled fields, and whether anything constrains it."""

    fields: tuple[str, ...]
    conditions: tuple[str, ...]

    @property
    def determined(self) -> bool:
        return bool(self.conditions)

    @property
    def reason(self) -> str:
        if self.determined:
            return f"{', '.join(self.fields)} is determined by {', '.join(self.conditions)}"
        return (
            f"{', '.join(self.fields)} is constrained by nothing: no condition names any of these fields "
            "and none of them is coupled to a field that is"
        )


@dataclass(frozen=True)
class Identifiability:
    """The whole answer, per component and per field."""

    components: tuple[Component, ...] = ()
    determined: tuple[str, ...] = ()
    undetermined: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default=())
    derived: tuple[str, ...] = field(default=())

    @property
    def well_posed(self) -> bool:
        return not self.undetermined

    def describe(self) -> str:
        if self.well_posed:
            return f"well posed: {len(self.determined)} field(s) determined across {len(self.components)} component(s)"
        return f"under-determined: {', '.join(self.undetermined)}"


def _unknowns_of(spec) -> tuple[str, ...]:
    """The fields the equation solves for — the ones a condition has to determine.

    ``pde.fields`` is the term's list and it is the authority: a field the problem declares but the term
    never solves is an *output*, computed from the unknowns after the solve. ``von_mises_2d`` is the
    shipped example — ``vm`` is post-processed from the displacement — and treating it as an unknown would
    report a correct preset as under-determined.
    """
    term = tuple(getattr(getattr(spec, "pde", None), "fields", ()) or ())
    if term:
        return term
    return tuple(getattr(spec, "fields", ()) or ())


def _derived_of(spec, unknowns: tuple[str, ...]) -> tuple[str, ...]:
    """Fields the problem declares that the equation does not solve: computed, not constrained."""
    declared = tuple(getattr(spec, "fields", ()) or ())
    return tuple(name for name in declared if name not in unknowns)


def _coupling(spec, fields: tuple[str, ...]) -> dict[str, set[str]]:
    """Who is coupled to whom: the PDE term joins its fields, and an interface joins the two it names."""
    graph: dict[str, set[str]] = {name: set() for name in fields}
    pde_fields = tuple(getattr(getattr(spec, "pde", None), "fields", ()) or ())
    for left in pde_fields:
        for right in pde_fields:
            if left != right and left in graph and right in graph:
                graph[left].add(right)
    for condition in getattr(spec, "conditions", ()) or ():
        if getattr(condition, "kind", "") == "interface":
            named = [f for f in (getattr(condition, "fields", ()) or ()) if f in graph]
            for left in named:
                for right in named:
                    if left != right:
                        graph[left].add(right)
    return graph


def _constrained_fields(condition) -> tuple[str, ...]:
    """The solved fields a condition constrains.

    A Neumann condition on a thermal case names the *flux* or the coefficient — ``q_heat``, ``h``,
    ``T_ref`` — and carries the solved field in ``thermal_bc['T_field']``. Reading only ``fields`` is how
    four shipped thermal presets came out looking unconstrained while every one of them has a boundary
    condition on ``T``.
    """
    named = [name for name in (getattr(condition, "fields", ()) or ())]
    thermal = getattr(condition, "thermal_bc", None)
    if isinstance(thermal, dict) and thermal.get("T_field"):
        named.append(thermal["T_field"])
    return tuple(named)


def _conditions_by_field(spec, fields: tuple[str, ...]) -> dict[str, list[str]]:
    """Which conditions name each field, by the condition's own name so a message can point at it."""
    touching: dict[str, list[str]] = {name: [] for name in fields}
    for index, condition in enumerate(getattr(spec, "conditions", ()) or ()):
        kind = getattr(condition, "kind", "")
        if kind not in _CONSTRAINING and kind != "interface":
            continue
        label = getattr(condition, "name", "") or f"{kind}[{index}]"
        for name in _constrained_fields(condition):
            if name in touching:
                touching[name].append(label)
    return touching


def analyse(spec) -> Identifiability:
    """Every component of the coupling graph, and whether anything determines it."""
    fields = _unknowns_of(spec)
    derived = _derived_of(spec, fields)
    if not fields:
        return Identifiability(notes=("the specification declares no field, so there is nothing to determine",))
    if not tuple(getattr(spec, "conditions", ()) or ()):
        # An integral equation, a surrogate, a fit: the equation *is* the whole specification and there is
        # no boundary to constrain. With no conditions there is no inconsistency to find, and reporting
        # every field as undetermined would be this check mistaking a different kind of problem for a bug.
        return Identifiability(
            components=(Component(tuple(sorted(fields)), ()),),
            determined=tuple(sorted(fields)),
            notes=(
                "the specification declares no condition at all: this check compares conditions against "
                "fields, and with none there is nothing to compare — the equation determines the field",
            ),
            derived=derived,
        )

    graph = _coupling(spec, fields)
    touching = _conditions_by_field(spec, fields)

    seen: set[str] = set()
    components: list[Component] = []
    for start in fields:
        if start in seen:
            continue
        stack, group = [start], []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            group.append(node)
            stack.extend(sorted(graph[node] - seen))
        conditions = sorted({label for name in group for label in touching[name]})
        components.append(Component(tuple(sorted(group)), tuple(conditions)))

    determined = tuple(sorted(name for c in components if c.determined for name in c.fields))
    undetermined = tuple(sorted(name for c in components if not c.determined for name in c.fields))
    notes = []
    if derived:
        notes.append(
            f"{', '.join(derived)} is declared by the problem and not solved by the equation: it is an "
            "output computed from the unknowns, so it needs no condition"
        )
    for component in components:
        if component.determined and len(component.fields) > 1 and len(component.conditions) == 1:
            notes.append(
                f"{', '.join(component.fields)} is closed by a single condition through the coupling; "
                "whether that is enough is the compiler's decision, not this check's"
            )
    return Identifiability(tuple(components), determined, undetermined, tuple(notes), derived)


def require_identifiable(spec) -> Identifiability:
    """The same analysis, as a refusal. Returns the report when the specification is well posed."""
    report = analyse(spec)
    if not report.well_posed:
        raise UnderDetermined(report)
    return report
