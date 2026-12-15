"""Components that compose through typed ports, each keeping its own validation evidence, at their own rates.

Two things a coupled system needs that a solver does not give you.

**The ports have to match.** A thermal component hands out a heat flux in W/m2; a structural one takes a
temperature in K. Joining them is a modelling error, and the failure it produces is not a stack trace -- it is a
number that looks plausible. So a component declares its ports with a quantity and a unit, the system checks every
connection against them, and a mismatch is refused with both port names in the message.

**The evidence has to survive composition.** Each component is validated on its own -- against a bench, a
closed-form answer, an earlier solver -- and that record is the only thing anybody knows about it. Composing
components must not launder it into "the system was validated". Every component carries its ``evidence``, the
system hands it back unchanged and keyed by component, and the system's own record says what it did *not* check.

The third thing is rate. A thermal component with a 10 s time constant and a structural one at 1 ms cannot both
advance at the same step, so :meth:`System.run` advances on the smallest step and each component steps when its
own interval is due, with every component's own count recorded.

At an interface the fields are transferred with :func:`~.transfer.transfer_1d`, and every transfer is measured:
the conservation error, the constant-preservation error and the accuracy, from
:func:`~.transfer.check` -- so a coupling that loses mass at a non-matching interface says so instead of
smoothing the loss into the answer.

    >>> hot = Component("pipe", [Port("q", "heat flux", "W/m2", "out")], step=lambda dt, u: {"q": 100.0})
    >>> wall = Component("wall", [Port("q_in", "heat flux", "W/m2", "in")], step=lambda dt, u: {"T": u["q_in"]})
    >>> s = System([hot, wall], [("pipe.q", "wall.q_in")])
    >>> s.problems
    []
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .transfer import check as transfer_check

__all__ = ["Port", "Component", "System", "Connection", "PortMismatch"]

DIRECTIONS = ("in", "out")


class PortMismatch(ValueError):
    """Two ports cannot be joined: different quantity, different unit, or the wrong direction."""


@dataclass(frozen=True)
class Port:
    """One named, quantitied, united way in or out of a component."""

    name: str
    quantity: str          # "heat flux", "temperature", "mass flow"
    unit: str              # "W/m2", "K", "kg/s"
    direction: str = "in"

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"port {self.name!r}: direction must be one of {DIRECTIONS}, got {self.direction!r}")
        if not self.quantity or not self.unit:
            raise ValueError(f"port {self.name!r} declares no quantity or no unit: a port without them is a name, "
                             "not an interface")

    def matches(self, other: Port) -> str:
        """``""`` when the two can be joined, else why not."""
        if self.direction == other.direction:
            return f"{self.name!r} and {other.name!r} are both {self.direction!r}"
        if self.quantity != other.quantity:
            return f"{self.name!r} carries {self.quantity!r}, {other.name!r} carries {other.quantity!r}"
        if self.unit != other.unit:
            return f"{self.name!r} is in {self.unit!r}, {other.name!r} is in {other.unit!r}"
        return ""


@dataclass
class Component:
    """A black box with declared ports, its own step, and the validation record it was accepted on.

    ``step(dt, inputs) -> outputs`` is called with the inputs its ``in`` ports name and must return a value for
    each ``out`` port. ``evidence`` is whatever the component was validated with -- a measured error, a
    reference, a protocol id -- and this module never reads or rewrites it.
    """

    name: str
    ports: list[Port]
    step: Callable[[float, Mapping[str, Any]], Mapping[str, Any]] | None = None
    evidence: Any = None
    rate: float = 1.0          # its own time step, in the system's time unit

    def __post_init__(self) -> None:
        self.ports = list(self.ports)
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"component name {self.name!r} is not an identifier")
        seen = [p.name for p in self.ports]
        if len(set(seen)) != len(seen):
            raise ValueError(f"component {self.name!r} declares a port twice: {sorted(seen)}")
        if self.rate <= 0:
            raise ValueError(f"component {self.name!r}: rate must be positive, got {self.rate}")

    @property
    def inputs(self) -> list[Port]:
        return [p for p in self.ports if p.direction == "in"]

    @property
    def outputs(self) -> list[Port]:
        return [p for p in self.ports if p.direction == "out"]

    def port(self, name: str) -> Port:
        for p in self.ports:
            if p.name == name:
                return p
        raise KeyError(f"component {self.name!r} has no port {name!r}; it has {[p.name for p in self.ports]}")


@dataclass(frozen=True)
class Connection:
    """``source.out -> target.in``, resolved to the two ports."""

    source: str    # "component.port"
    target: str    # "component.port"


@dataclass
class System:
    """Components joined by typed connections, run on the smallest of their rates."""

    components: Sequence[Component]
    connections: Sequence[Any] = ()
    name: str = "system"
    #: inputs that are boundary conditions rather than wiring: ``"component.port"`` names given from outside,
    #: which is what a system is driven by. An input that is neither fed nor declared here is a wiring error.
    boundaries: Sequence[str] = ()
    problems: list[str] = field(default_factory=list)
    traces: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.components = list(self.components)
        names = [c.name for c in self.components]
        if len(set(names)) != len(names):
            raise ValueError(f"two components share a name: {sorted(names)}")
        self.connections = [c if isinstance(c, Connection) else Connection(*c) for c in self.connections]
        self.problems = self.check()

    # -- the interface ---------------------------------------------------------------------------------------
    def _port(self, ref: str) -> tuple[Component, Port]:
        comp, _, port = str(ref).partition(".")
        if not comp or not port:
            raise ValueError(f"{ref!r} must be 'component.port'")
        for c in self.components:
            if c.name == comp:
                return c, c.port(port)
        raise KeyError(f"no component {comp!r}; the system has {[c.name for c in self.components]}")

    def order(self) -> list[str]:
        """Components in the order a step must run them: every producer before the consumers it feeds."""
        edges: dict[str, set[str]] = {c.name: set() for c in self.components}
        for conn in self.connections:
            src = conn.source.split(".", 1)[0]
            dst = conn.target.split(".", 1)[0]
            if src != dst:
                edges[dst].add(src)
        out: list[str] = []
        while edges:
            ready = sorted(n for n, deps in edges.items() if not (deps - set(out)))
            if not ready:
                raise ValueError(f"the connections form a cycle through {sorted(edges)}: a coupled system has to "
                                 "be stepped in some order, and this one has none")
            for name in ready:
                out.append(name)
                edges.pop(name)
        return out

    def check(self) -> list[str]:
        """Every problem with the wiring, as sentences -- an empty list is a composable system."""
        problems: list[str] = []
        fed: set[str] = set()
        used: set[str] = set()
        for conn in self.connections:
            src, dst = self._port(conn.source), self._port(conn.target)
            why = src[1].matches(dst[1])
            if why:
                problems.append(f"connection {conn.source} -> {conn.target}: {why}")
            if src[1].direction != "out" or dst[1].direction != "in":
                problems.append(f"connection {conn.source} -> {conn.target}: a connection runs from an 'out' port "
                                f"to an 'in' port, this one runs {src[1].direction} -> {dst[1].direction}")
            fed.add(f"{dst[0].name}.{dst[1].name}")
            used.add(f"{src[0].name}.{src[1].name}")
        boundary = set(self.boundaries)
        for comp in self.components:
            for port in comp.inputs:
                name = f"{comp.name}.{port.name}"
                if name not in fed and name not in boundary:
                    problems.append(f"{name} is an input with nothing feeding it")
        self.traces["unused_outputs"] = sorted(
            f"{c.name}.{p.name}" for c in self.components for p in c.outputs
            if f"{c.name}.{p.name}" not in used)
        return problems

    def evidence(self) -> dict[str, Any]:
        """What each component was validated with, keyed by component and handed back untouched."""
        return {c.name: c.evidence for c in self.components}

    def validated(self) -> dict[str, bool]:
        """Which components carry an evidence record at all: the system does not validate them for you."""
        return {c.name: c.evidence is not None for c in self.components}

    # -- running ---------------------------------------------------------------------------------------------
    def run(self, *, until: float, state: Mapping[str, Any] | None = None,
            snapshot: Callable[[str, Mapping[str, Any]], Any] | None = None) -> dict[str, Any]:
        """Advance the system to ``until`` on the smallest step, each component at its own rate.

        ``state`` is the initial value of every port, by ``"component.port"``. ``snapshot`` (optional) is called
        after every base step with the component's name and output and may return anything -- it is how an
        interface field is handed to :meth:`conservation` without this loop knowing about meshes.
        """
        if until <= 0:
            raise ValueError(f"until must be positive, got {until}")
        if self.problems:
            raise PortMismatch(f"the system does not compose: {self.problems}")
        state = dict(state or {})
        links: dict[str, list[Connection]] = {}
        for conn in self.connections:
            links.setdefault(conn.source.split(".", 1)[0], []).append(conn)
        dt_base = min(c.rate for c in self.components)
        steps = int(round(until / dt_base))
        calls: dict[str, int] = {c.name: 0 for c in self.components}
        owed: dict[str, float] = {c.name: 0.0 for c in self.components}
        starved: dict[str, int] = {c.name: 0 for c in self.components}
        history: list[dict[str, Any]] = []
        by_name = {c.name: c for c in self.components}
        for k in range(steps):
            for name in self.order():
                comp = by_name[name]
                owed[comp.name] += dt_base
                if owed[comp.name] + 1e-12 < comp.rate:
                    continue
                dt = owed[comp.name]
                feed = {p.name: state.get(f"{comp.name}.{p.name}") for p in comp.inputs}
                if any(v is None for v in feed.values()):
                    # its producer has not stepped yet at this instant: keep the time owed and try again on the
                    # next base step, rather than advancing on a value that is not there
                    starved[comp.name] += 1
                    continue
                owed[comp.name] = 0.0
                if comp.step is None:
                    out = {}
                else:
                    out = dict(comp.step(dt, feed) or {})
                missing = [p.name for p in comp.outputs if p.name not in out]
                if missing:
                    raise ValueError(f"component {comp.name!r} returned nothing for its output port(s) {missing}")
                for p in comp.outputs:
                    state[f"{comp.name}.{p.name}"] = out[p.name]
                calls[comp.name] += 1
                if snapshot is not None:
                    record = snapshot(comp.name, out)
                    if record is not None:
                        history.append({"step": k, "t": (k + 1) * dt_base, "component": comp.name,
                                        "record": record})
                # hand each output to the ports it feeds, so the next component sees it in the same step
                for conn in links.get(comp.name, ()):
                    source_port = conn.source.split(".", 1)[1]
                    target_comp, target_port = self._port(conn.target)
                    state[f"{target_comp.name}.{target_port.name}"] = out[source_port]
        self.traces["calls"] = calls
        self.traces["dt_base"] = dt_base
        self.traces["starved"] = starved
        never = [f"{c.name}.{p.name}" for c in self.components for p in c.inputs
                 if state.get(f"{c.name}.{p.name}") is None]
        if never:
            raise ValueError(f"nothing ever reached {never}: a component cannot advance on an input that never "
                             "arrives, and the run would have reported a state it invented")
        return {"state": state, "calls": calls, "dt_base": dt_base, "history": history}

    # -- the interface, measured ------------------------------------------------------------------------------
    @staticmethod
    def conservation(source_edges: Any, target_edges: Any, values: Any, *, tol: float = 1e-10) -> dict[str, Any]:
        """Measure one interface transfer: conservation, constant preservation and accuracy.

        ``True`` in ``conserved`` means the transfer neither created nor destroyed the quantity, to ``tol``.
        A non-matching interface is the case this exists for: the two discretisations need not share a single
        cell boundary, and the integral must still be the same on both sides.
        """
        result = transfer_check(source_edges, target_edges, values)
        result["conserved"] = bool(result["conservation_error"] <= tol)
        result["tol"] = float(tol)
        if not result["conserved"]:
            result["why"] = (f"the integral went from {result['integral_before']:.12g} to "
                             f"{result['integral_after']:.12g} "
                             f"(relative {result['conservation_error']:.3e} > {tol:.1e})")
        return result
