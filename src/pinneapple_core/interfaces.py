"""The surface between two subdomains, and what has to hold across it.

A domain with a hole in it, a conjugate heat transfer case, a fluid next to a solid: each is two regions
that meet, and the physics at the meeting is a condition neither region owns. Writing it down as an
:class:`Interface` — *these two subdomains, across this tag pair, exchange these fields, under this
condition* — is what makes the coupling checkable before anything is meshed.

The condition kinds are the three that close a second-order operator across a surface:

``continuity``
    the field and its normal derivative agree (a monolithic solve, or a Dirichlet transfer).
``flux``
    the normal flux is conserved and the fields may jump (``k1 dT1/dn = k2 dT2/dn``).
``robin``
    a linear combination of value and flux is prescribed (a convective boundary standing in for a
    third region that is not modelled).

What this refuses: an interface whose two sides are the same subdomain, one that exchanges no field, and
one whose tags are attached to a side that is not in the interface. Those are the three ways an interface
silently becomes a no-op — the solver runs, the two regions are simply not coupled, and the answer looks
plausible.

    >>> from pinneapple_core.interfaces import Interface
    >>> Interface("fluid", "solid", fields=("T",), kind="flux", tags={"fluid": "wall", "solid": "hot"})
    Interface(fluid -> solid, fields=('T',), kind='flux')

:func:`check` is the pass over a whole problem: every interface names subdomains that exist, and no two
interfaces claim the same pair of fields across the same pair of sides.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

#: The ways two regions can be joined, and what each one prescribes.
KINDS: dict[str, str] = {
    "continuity": "the field and its normal derivative agree across the surface",
    "flux": "the normal flux is conserved; the fields themselves may jump",
    "robin": "a linear combination of value and flux is prescribed",
}


@dataclass(frozen=True)
class Interface:
    """Two subdomains that meet, the fields they exchange, and the condition that closes them."""

    left: str
    right: str
    fields: tuple[str, ...]
    kind: str = "continuity"
    tags: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.left or not self.right:
            raise ValueError("an interface needs two named subdomains; an unnamed side cannot be found later")
        if self.left == self.right:
            raise ValueError(
                f"an interface joins two different subdomains; both sides are {self.left!r}. A surface "
                "inside one region is a boundary condition, not an interface."
            )
        if not self.fields:
            raise ValueError(
                "an interface must exchange at least one field; one that exchanges nothing couples nothing "
                "while looking like it does"
            )
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}; got {self.kind!r}")
        unknown = set(self.tags) - {self.left, self.right}
        if unknown:
            raise ValueError(
                f"tags name {sorted(unknown)}, which is not a side of this interface "
                f"({self.left!r}, {self.right!r})"
            )

    @property
    def sides(self) -> tuple[str, str]:
        return (self.left, self.right)

    def other(self, side: str) -> str:
        """The subdomain on the far side of ``side``."""
        if side == self.left:
            return self.right
        if side == self.right:
            return self.left
        raise KeyError(f"{side!r} is not a side of this interface ({self.left!r}, {self.right!r})")

    def describe(self) -> str:
        tags = ", ".join(f"{side}:{tag}" for side, tag in sorted(self.tags.items())) or "no tags"
        return f"{self.left} <-> {self.right} over {', '.join(self.fields)} ({self.kind}; {tags})"


def check(interfaces: Sequence[Interface], subdomains: Iterable[str]) -> list[str]:
    """Everything wrong with a set of interfaces, as sentences. Empty is the only acceptable answer.

    ``subdomains`` is the set of region names the problem actually declares — an interface naming one that
    does not exist is a typo that would otherwise surface as a missing coupling much later.
    """
    known = set(subdomains)
    problems: list[str] = []
    seen: dict[tuple[str, str, str], Interface] = {}
    for interface in interfaces:
        for side in interface.sides:
            if side not in known:
                problems.append(
                    f"interface {interface.left!r} <-> {interface.right!r} names subdomain {side!r}, which "
                    f"the problem does not declare (it has {sorted(known) or 'none'})"
                )
        pair = _pair_key(interface)
        for name in interface.fields:
            key = (pair, name, interface.kind)
            if key in seen:
                problems.append(
                    f"{interface.left!r} <-> {interface.right!r} declares field {name!r} twice under "
                    f"{interface.kind!r}; one surface cannot carry two conditions for one field"
                )
            seen[key] = interface
    return problems


def _pair_key(interface: Interface) -> str:
    return "|".join(sorted(interface.sides))
