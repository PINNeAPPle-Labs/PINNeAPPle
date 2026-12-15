"""A small materials library where every number says where it came from and over what it holds.

The library already had a :class:`~pinneapple_core.ontology.Material` that refuses a property without a
unit. It did not have a place where a material's numbers were written down *with* their unit, the handbook they
were read from, and the temperature range over which they are true -- the closed-form modules each carried
their own small table, which ``docs/program/DUPLICATION.md`` records as an open duplication.

So this is that place, and it is deliberately small: three metals and water, each property a
:class:`Sourced` with a value, a unit, the reference it was read from and the range over which the reference
states it. The point is not to be a database. The point is that ``get("AISI 304")["E"]`` returns
``193000000000 Pa`` *and* ``"20 degC to 100 degC"`` and the handbook, and that asking for a property nobody
sourced raises :class:`UnsourcedProperty` instead of returning a float that looks the same as a sourced one.

    >>> steel = get("AISI 304")
    >>> steel["E"].value
    193000000000.0
    >>> steel["E"].source
    'ASM Handbook Vol. 2, stainless steels (nominal, 20 degC)'

Values are nominal handbook figures at the stated condition, not a certified material property. A design that
depends on the last digit needs the mill certificate, not this table; what this table is for is the number that
enters a model, with a citation a reader can follow.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Sourced", "MaterialRecord", "UnsourcedProperty", "UnknownMaterial", "LIBRARY", "get", "list_materials"]


class UnsourcedProperty(KeyError):
    """The property is not in the library with a reference and a validity range."""


class UnknownMaterial(KeyError):
    """No material under that name."""


@dataclass(frozen=True)
class Sourced:
    """One property: its value in SI, the unit it is in, where it was read, and where it holds."""

    value: float
    unit: str
    source: str
    validity: tuple[float, float]      # inclusive range of the condition the value is stated for
    condition: str = ""                # what the range is a range of, e.g. "temperature in degC"

    def __post_init__(self) -> None:
        if not self.unit:
            raise UnsourcedProperty("a property without a unit is a number whose meaning is a guess")
        if not self.source:
            raise UnsourcedProperty("a property without a source cannot be checked against anything")
        lo, hi = self.validity
        if not hi >= lo:
            raise ValueError(f"validity range ({lo}, {hi}) is not a range")

    def holds_at(self, x: float) -> bool:
        lo, hi = self.validity
        return lo <= x <= hi

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit, "source": self.source, "validity": list(self.validity),
                "condition": self.condition}


@dataclass(frozen=True)
class MaterialRecord:
    """One material: its name, the names it is also known by, and its sourced properties."""

    name: str
    properties: Mapping[str, Sourced] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    def __getitem__(self, prop: str) -> Sourced:
        try:
            item = self.properties[prop]
        except KeyError:
            raise UnsourcedProperty(
                f"{self.name} has no sourced {prop!r}: it has {sorted(self.properties)}") from None
        if not isinstance(item, Sourced) or not item.source or not item.unit:
            raise UnsourcedProperty(f"{self.name}.{prop} is present but carries no source or no unit")
        return item

    def __contains__(self, prop: object) -> bool:
        return prop in self.properties

    def keys(self) -> list[str]:
        return sorted(self.properties)

    def at(self, condition: float) -> dict[str, Sourced]:
        """The properties that state a value at ``condition`` (temperature in degC, see each one's condition)."""
        return {name: item for name, item in self.properties.items() if item.holds_at(condition)}


_ROOM = (20.0, 100.0)

LIBRARY: dict[str, MaterialRecord] = {
    "AISI 304": MaterialRecord(
        name="AISI 304",
        aliases=("304", "1.4301", "18-8"),
        properties={
            "density": Sourced(8000.0, "kg/m3", "ASM Handbook Vol. 2, stainless steels (nominal)", _ROOM, "degC"),
            "E": Sourced(193e9, "Pa", "ASM Handbook Vol. 2, stainless steels (nominal, 20 degC)", (20.0, 20.0),
                         "degC"),
            "nu": Sourced(0.29, "-", "ASM Handbook Vol. 2, stainless steels (nominal)", _ROOM, "degC"),
            "k": Sourced(16.2, "W/(m K)", "ASM Handbook Vol. 2, stainless steels (nominal, 20 degC)", (20.0, 20.0),
                         "degC"),
            "cp": Sourced(500.0, "J/(kg K)", "ASM Handbook Vol. 2, stainless steels (nominal)", _ROOM, "degC"),
        },
    ),
    "Al 6061-T6": MaterialRecord(
        name="Al 6061-T6",
        aliases=("6061-T6", "6061"),
        properties={
            "density": Sourced(2700.0, "kg/m3", "ASM Handbook Vol. 2, aluminium alloys (nominal)", _ROOM, "degC"),
            "E": Sourced(68.9e9, "Pa", "ASM Handbook Vol. 2, aluminium alloys (nominal, 20 degC)", (20.0, 20.0),
                         "degC"),
            "nu": Sourced(0.33, "-", "ASM Handbook Vol. 2, aluminium alloys (nominal)", _ROOM, "degC"),
            "k": Sourced(167.0, "W/(m K)", "ASM Handbook Vol. 2, aluminium alloys (nominal, 20 degC)", (20.0, 20.0),
                         "degC"),
            "cp": Sourced(896.0, "J/(kg K)", "ASM Handbook Vol. 2, aluminium alloys (nominal)", _ROOM, "degC"),
        },
    ),
    "carbon steel A36": MaterialRecord(
        name="carbon steel A36",
        aliases=("A36", "S275"),
        properties={
            "density": Sourced(7850.0, "kg/m3", "ASM Handbook Vol. 1, carbon steels (nominal)", _ROOM, "degC"),
            "E": Sourced(200e9, "Pa", "ASM Handbook Vol. 1, carbon steels (nominal, 20 degC)", (20.0, 20.0), "degC"),
            "nu": Sourced(0.30, "-", "ASM Handbook Vol. 1, carbon steels (nominal)", _ROOM, "degC"),
            "k": Sourced(50.0, "W/(m K)", "ASM Handbook Vol. 1, carbon steels (nominal, 20 degC)", (20.0, 20.0),
                         "degC"),
            "cp": Sourced(486.0, "J/(kg K)", "ASM Handbook Vol. 1, carbon steels (nominal)", _ROOM, "degC"),
        },
    ),
    "water": MaterialRecord(
        name="water",
        aliases=("H2O",),
        properties={
            "density": Sourced(998.2, "kg/m3", "Incropera et al., Fundamentals of Heat and Mass Transfer, Table A.6",
                               (20.0, 20.0), "degC"),
            "mu": Sourced(1.002e-3, "Pa s", "Incropera et al., Table A.6 (20 degC)", (20.0, 20.0), "degC"),
            "k": Sourced(0.598, "W/(m K)", "Incropera et al., Table A.6 (20 degC)", (20.0, 20.0), "degC"),
            "cp": Sourced(4182.0, "J/(kg K)", "Incropera et al., Table A.6 (20 degC)", (20.0, 20.0), "degC"),
        },
    ),
}


def list_materials() -> list[str]:
    """The names in the library, in the order they are written."""
    return list(LIBRARY)


def get(name: str) -> MaterialRecord:
    """The material under ``name`` or one of its aliases; an unknown name lists what is there."""
    if name in LIBRARY:
        return LIBRARY[name]
    folded = name.strip().lower().replace(" ", "")
    for record in LIBRARY.values():
        if folded in {a.lower().replace(" ", "") for a in (record.name, *record.aliases)}:
            return record
    raise UnknownMaterial(f"no material {name!r}: the library has {list_materials()}")
