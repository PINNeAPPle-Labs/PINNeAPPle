"""The interface an exported FMU declares: its variables, the units they are in, and the domain it was checked in.

Three things live here and nowhere else, so that the model description, the generated slave and the payload manifest
cannot disagree about them:

* :class:`Variable` -- one FMI 2.0 ``ScalarVariable`` of the exported interface: a name that is a Python identifier,
  a unit in the spelling FMI tools expect, a start value and, for an input, the range it is defined on.
* the unit machinery -- :func:`standard_unit` turns the spellings that reach the library from a header or a
  ``PhysicalSample`` (``"kelvin"``, ``"m/sec"``, ``"kg/(m*s)"``) into the FMI spelling (``"K"``, ``"m/s"``,
  ``"kg/(m*s)"``), and :func:`unit_dimension` turns a unit into the exponents of the SI base units that FMI's
  ``<BaseUnit>`` element carries. A unit the library cannot parse is refused instead of written into the file, so a
  typo becomes an error here rather than a wrong number in somebody's Simulink.
* :class:`Validity` -- the domain the FMU reports on at run time. It is either a box (an
  :class:`~pinneapple_physics.physics_audit.assumptions.Envelope`) or a full
  :class:`~pinneapple_physics.physics_audit.assumptions.ModelProfile` whose assumptions the audit checks, so the
  ``valid`` output of the FMU means the same thing as ``audit_assumptions`` inside the library.

Nothing here imports torch, fmpy or the physics-audit package at import time: the FMU carries its own copy of the
audit and the exporter only needs the numbers.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FMU_SCHEMA",
    "FMI_VERSION",
    "VALIDITY_OUTPUTS",
    "Variable",
    "Validity",
    "standard_unit",
    "unit_dimension",
    "base_unit",
    "resolve_validity",
]

#: Schema tag written into ``resources/model.json`` and into the vendor annotations.
FMU_SCHEMA = "pinneapple.fmu/1"

#: The FMI version this package writes. Model Exchange and FMI 3.0 are named as future work in the issue, not here.
FMI_VERSION = "2.0"

#: The three variables every exported FMU carries beyond the model's own outputs, in this order.
VALIDITY_OUTPUTS = ("valid", "compatibility", "diagnosis")

#: ``pinneapple_data.physical_units.Dim`` is (m, kg, s, K, A, mol); FMI 2.0's ``<BaseUnit>`` names them and adds cd and
#: rad. The order of this tuple is the order of the exponents, not of the XML attributes.
_SI_BASE = ("m", "kg", "s", "K", "A", "mol")

# ----------------------------------------------------------------------------------------------------- units

#: Spellings that reach this module from headers, ``PhysicalSample`` metadata and hand-written configs, and the FMI
#: spelling each one stands for. Only spellings a reader of the XML would not recognise are listed: ``"Pa"``,
#: ``"m/s"`` and ``"kg/m^3"`` are already right and are left untouched.
_UNIT_SPELLINGS = {
    "kelvin": "K", "kelvins": "K", "degk": "K", "deg k": "K",
    "celsius": "°C", "degc": "°C", "deg c": "°C", "centigrade": "°C",
    "fahrenheit": "°F", "degf": "°F", "deg f": "°F",
    "rankine": "°R", "degr": "°R", "deg r": "°R",
    "pascal": "Pa", "pascals": "Pa", "newton": "N", "newtons": "N",
    "joule": "J", "joules": "J", "watt": "W", "watts": "W", "watt_hour": "Wh",
    "second": "s", "seconds": "s", "sec": "s", "secs": "s",
    "minute": "min", "minutes": "min", "mins": "min",
    "hour": "h", "hours": "h", "hr": "h", "hrs": "h",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilogram": "kg", "kilograms": "kg", "gram": "g", "grams": "g",
    "hertz": "Hz", "radian": "rad", "radians": "rad", "degree": "deg", "degrees": "deg",
    "mole": "mol", "moles": "mol", "ampere": "A", "amperes": "A", "amp": "A", "amps": "A",
    "volt": "V", "volts": "V", "ohm": "ohm", "ohms": "ohm",
    "metre_per_second": "m/s", "meter_per_second": "m/s", "mps": "m/s", "m/sec": "m/s",
    "kmh": "km/h", "kph": "km/h", "kmph": "km/h",
    "fraction": "1", "dimensionless": "1",
}

_TOKEN = re.compile(r"[A-Za-zµμ°Ω][A-Za-zµμ°Ω_]*")


def _physical_units():
    """``pinneapple_data.physical_units``, imported where it is used: the module is standard-library only, but the
    package around it is not, and a caller that only declares a unit should not pay for it."""
    from pinneapple_data import physical_units

    return physical_units


def _parse(text: str):
    return _physical_units().parse_unit(text)


def standard_unit(text: str) -> str:
    """The FMI spelling of ``text``: ``"kelvin"`` -> ``"K"``, ``"m/sec"`` -> ``"m/s"``, ``"m/s"`` -> ``"m/s"``.

    The result is re-parsed and compared with the input (factor, dimension and offset); when respelling would change
    what the unit means -- a token the table does not know, an expression the token pass would mangle -- the input is
    returned unchanged, because a unit that is merely unusual is still the unit the model is in.

    Raises
    ------
    ``pinneapple_data.physical_units.UnitError``
        when the library cannot parse the unit at all. A unit nobody can parse is not written into the FMU: the
        importer would show it, believe it, and convert nothing.
    """
    raw = re.sub(r"\s+", " ", str(text).strip())
    if not raw:
        return ""
    parsed = _parse(raw)

    def respell(match: re.Match[str]) -> str:
        token = match.group(0)
        hit = _UNIT_SPELLINGS.get(token) or _UNIT_SPELLINGS.get(token.lower())
        return hit if hit else token

    candidate = _TOKEN.sub(respell, raw)
    if candidate == raw:
        return raw
    try:
        other = _parse(candidate)
    except Exception:                      # noqa: BLE001 - an unparseable respelling is simply not used
        return raw
    same = (math.isclose(other.factor, parsed.factor, rel_tol=0.0, abs_tol=1e-12)
            and math.isclose(other.offset, parsed.offset, rel_tol=0.0, abs_tol=1e-9)
            and tuple(other.dim) == tuple(parsed.dim))
    return candidate if same else raw


def unit_dimension(text: str) -> dict[str, int]:
    """The exponents of the SI base units of ``text``, as ``<BaseUnit>`` attributes: ``"Pa"`` -> ``{"kg": 1, "m": -1,
    "s": -2}``. An empty string is dimensionless and returns ``{}``.

    Raises the same ``UnitError`` as :func:`standard_unit`.
    """
    if not str(text).strip():
        return {}
    dim = _parse(str(text)).dim
    return {name: int(power) for name, power in zip(_SI_BASE, dim, strict=False) if power}


def base_unit(text: str) -> dict[str, Any]:
    """The ``<BaseUnit>`` element body for ``text``: the exponents, plus ``factor``/``offset`` when the unit is not
    exactly the SI combination (``"bar"`` -> ``{"factor": 1e5, ...}``), because FMI defines
    ``BaseUnit_value = factor * Unit_value + offset``.
    """
    attributes: dict[str, Any] = unit_dimension(text)
    if not attributes:
        return attributes
    parsed = _parse(str(text))
    if not math.isclose(parsed.factor, 1.0, rel_tol=1e-12, abs_tol=0.0):
        attributes["factor"] = float(parsed.factor)
    if not math.isclose(parsed.offset, 0.0, rel_tol=0.0, abs_tol=1e-12):
        attributes["offset"] = float(parsed.offset)
    return attributes


# --------------------------------------------------------------------------------------------------- variables

@dataclass(frozen=True)
class Variable:
    """One variable of the exported interface, in the words the model description uses.

    Parameters
    ----------
    name
        The variable name. Must be a Python identifier as well: the FMU is a Python module, and FMI's structured
        naming (letters, digits and underscores, starting with a letter or an underscore) is the same grammar.
    unit
        The unit the numbers are in. Normalised to the FMI spelling (see :func:`standard_unit`) and refused when the
        library cannot parse it.
    start
        The value before the model is asked anything, and the value the importer shows.
    minimum, maximum
        The range the variable is defined on, written as FMI ``min``/``max``. For an input they are also what the
        ``valid`` output of the FMU is computed from when no ``validity`` is given.
    description
        One line a reader of the model description sees. It reaches the tool on the other side, so it says what the
        number means, not what the code does.
    """

    name: str
    unit: str = ""
    start: float = 0.0
    minimum: float | None = None
    maximum: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        name = str(self.name)
        if not name.isidentifier():
            raise ValueError(
                f"variable name {name!r} is not an identifier: FMI 2.0 structured naming expects letters, digits and "
                "underscores, starting with a letter or an underscore, and the generated slave reads the variable as "
                "an attribute of its own class")
        unit = standard_unit(self.unit) if self.unit else ""
        start = float(self.start)
        if not math.isfinite(start):
            raise ValueError(f"variable {name!r}: start {self.start!r} is not a finite number")
        for label, value in (("minimum", self.minimum), ("maximum", self.maximum)):
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"variable {name!r}: {label} {value!r} is not a finite number")
        if self.minimum is not None and self.maximum is not None and float(self.minimum) > float(self.maximum):
            raise ValueError(f"variable {name!r}: minimum {self.minimum} is above maximum {self.maximum}")
        if self.minimum is not None and start < float(self.minimum):
            raise ValueError(f"variable {name!r}: start {start} is below its minimum {self.minimum}")
        if self.maximum is not None and start > float(self.maximum):
            raise ValueError(f"variable {name!r}: start {start} is above its maximum {self.maximum}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "description", str(self.description or ""))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "unit": self.unit, "start": self.start, "minimum": self.minimum,
                "maximum": self.maximum, "description": self.description}


def _as_variable(value: Any) -> Variable:
    """Accept a :class:`Variable`, a name, or a ``(name, unit)`` pair, so a short interface stays short."""
    if isinstance(value, Variable):
        return value
    if isinstance(value, str):
        return Variable(value)
    if isinstance(value, tuple) and 1 <= len(value) <= 2:
        return Variable(value[0], value[1] if len(value) > 1 else "")
    raise TypeError(f"{value!r} is not a variable: pass a Variable, a name, or a (name, unit) pair")


# ---------------------------------------------------------------------------------------------------- validity

@dataclass(frozen=True)
class Validity:
    """The domain the FMU reports on: a box over the inputs, or a model profile whose assumptions are audited.

    ``ranges`` maps an input name to the ``(low, high)`` it is defined over; ``profile`` (optional) is the
    :class:`~pinneapple_physics.physics_audit.assumptions.ModelProfile` the applicability checks read, and it is what
    turns the FMU's ``diagnosis`` output from "inside" / "outside" into "MARGINAL: incompressible, Ma = 0.32".

    The FMU never guesses this. :func:`resolve_validity` builds it from the declaration given to ``export_fmu`` or,
    when that is ``None``, from the ranges the inputs declare; an interface with neither is refused.
    """

    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    band: float = 0.1
    profile: Any = None

    def __post_init__(self) -> None:
        ranges: dict[str, tuple[float, float]] = {}
        for name, bounds in dict(self.ranges).items():
            low, high = float(bounds[0]), float(bounds[1])
            if not (math.isfinite(low) and math.isfinite(high)):
                raise ValueError(f"validity range of {name!r} is not finite: ({bounds[0]}, {bounds[1]})")
            if low > high:
                raise ValueError(f"validity range of {name!r} is inverted: ({low}, {high})")
            ranges[str(name)] = (low, high)
        if not ranges and self.profile is None:
            raise ValueError("a validity declaration needs either ranges or a model profile: the FMU's 'valid' "
                             "output would otherwise mean nothing")
        object.__setattr__(self, "ranges", ranges)

    # -- construction -------------------------------------------------------------------------------------------
    @classmethod
    def from_ranges(cls, ranges: Mapping[str, Any], *, band: float = 0.1) -> Validity:
        return cls(ranges={k: (float(v[0]), float(v[1])) for k, v in dict(ranges).items()}, band=band)

    @classmethod
    def from_envelope(cls, envelope: Any) -> Validity:
        """From a :class:`~pinneapple_physics.physics_audit.assumptions.Envelope`."""
        return cls(ranges=dict(envelope.ranges), band=float(getattr(envelope, "band", 0.1)))

    @classmethod
    def from_profile(cls, profile: Any) -> Validity:
        """From a :class:`~pinneapple_physics.physics_audit.assumptions.ModelProfile`; its envelope supplies the
        ranges (a profile without one is all assumptions, which is a legal domain)."""
        envelope = getattr(profile, "envelope", None)
        return cls(ranges=dict(envelope.ranges) if envelope is not None else {},
                   band=float(getattr(envelope, "band", 0.1)), profile=profile)

    @classmethod
    def from_inputs(cls, inputs: list[Variable]) -> Validity:
        """The box the inputs declare. Every input must carry ``minimum`` and ``maximum``: an FMU that reports its
        validity has to know what the valid values are."""
        missing = [v.name for v in inputs if v.minimum is None or v.maximum is None]
        if missing:
            raise ValueError(
                f"no validity declaration, and input(s) {missing} declare no (minimum, maximum) to take one from: "
                "give every input a range, or pass validity=ranges / validity=Envelope(...) / "
                "validity=ModelProfile(...)")
        return cls(ranges={v.name: (float(v.minimum), float(v.maximum)) for v in inputs})

    # -- what the FMU carries -----------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"kind": "envelope" if self.profile is None else "profile",
                                "ranges": {k: [v[0], v[1]] for k, v in self.ranges.items()},
                                "band": float(self.band)}
        if self.profile is not None:
            body["profile"] = _profile_to_dict(self.profile)
        return body


def _finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _profile_to_dict(profile: Any) -> dict[str, Any]:
    """A ``ModelProfile`` as data: every field of every assumption and of its conditions, with the infinities of an
    open-ended condition written as ``null`` so the payload stays JSON (FMI's model description is XML, and JSON with
    ``Infinity`` in it is not JSON)."""
    assumptions = []
    for assumption in getattr(profile, "assumptions", ()):
        assumptions.append({
            "name": assumption.name,
            "description": assumption.description,
            "breaks_into": assumption.breaks_into,
            "missing_mechanism": assumption.missing_mechanism,
            "conditions": [{"feature": c.feature, "lo": _finite(c.lo), "hi": _finite(c.hi),
                            "band": None if c.band is None else float(c.band),
                            "log": None if c.log is None else bool(c.log)}
                           for c in assumption.conditions],
        })
    envelope = getattr(profile, "envelope", None)
    return {
        "name": getattr(profile, "name", ""),
        "family": getattr(profile, "family", ""),
        "equations": list(getattr(profile, "equations", ()) or ()),
        "mechanisms": list(getattr(profile, "mechanisms", ()) or ()),
        "assumptions": assumptions,
        "envelope": (None if envelope is None else
                     {"ranges": {k: [float(v[0]), float(v[1])] for k, v in envelope.ranges.items()},
                      "band": float(getattr(envelope, "band", 0.1))}),
    }


def resolve_validity(validity: Any, inputs: list[Variable]) -> Validity:
    """The :class:`Validity` for ``validity`` (``None``, a mapping of ranges, an ``Envelope``, a ``ModelProfile`` or a
    :class:`Validity` itself) over ``inputs``."""
    if validity is None:
        return Validity.from_inputs(inputs)
    if isinstance(validity, Validity):
        return validity
    if isinstance(validity, Mapping):
        return Validity.from_ranges(validity)
    if hasattr(validity, "check") and hasattr(validity, "ranges"):
        return Validity.from_envelope(validity)
    if hasattr(validity, "assumptions"):
        return Validity.from_profile(validity)
    raise TypeError(f"{validity!r} is not a validity declaration: pass ranges {{name: (low, high)}}, an Envelope, a "
                    "ModelProfile, or a Validity")
