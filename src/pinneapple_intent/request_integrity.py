"""Fail closed when a scalar study would discard an expressly requested range."""
from __future__ import annotations

import re

_NUMBER = r"(?<![\w.])\d+(?:[.,]\d+)?"
# Require units on the second bound for an unambiguous numerical engineering
# interval. Avoid interpreting dates, chemical names and list indices as ranges.
_UNIT = r"(?:m(?:m|³/h|3/h|³/s|3/s|/s)?|cm|km|l/min|l/h|L/s|Pa|kPa|MPa|K|°C|degC|kg/s|%|N|W|s|min|h|bar)\b"
_RANGE = re.compile(
    rf"(?P<range>{_NUMBER}(?:\s*{_UNIT})?\s*(?:\ba\b|\bat[eé]\b|\bto\b|[-–—])\s*{_NUMBER}\s*{_UNIT})",
    re.IGNORECASE,
)


def requested_ranges(text: str) -> list[str]:
    return [m.group("range") for m in _RANGE.finditer(text)]


def laminar_scope(contract, text: str) -> str:
    """Reject the wrong scalar laminar law before a solver is scheduled."""
    import math

    if re.search(r"\b(?:turbulent[aoe]?|turbulent|curvas?|joelhos?|bends?|elbows?|refrigerante|refrigerant)\b",
                 text, re.IGNORECASE):
        return "A straight, laminar pipe model cannot price turbulent flow, local losses or refrigerants."
    if getattr(contract, "status", "") != "ready":
        return ""
    try:
        d, q, mu, rho = (float(contract.get(name)) for name in ("diameter", "flow_rate", "viscosity", "density"))
    except (ValueError, TypeError):
        return "The laminar regime could not be confirmed from the supplied values."
    if not all(math.isfinite(v) and v > 0 for v in (d, q, mu, rho)):
        return "Reynolds inputs must be positive and finite."
    reynolds = 4 * rho * q / (math.pi * d * mu)
    if reynolds >= 2300:
        return f"Reynolds {reynolds:.0f} is outside the admitted laminar range (Re < 2300)."
    return ""
