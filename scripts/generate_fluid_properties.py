"""Regenerate the property tables in ``fluid_properties`` from CoolProp.

CoolProp is not a dependency of the library: the tables are built once, pasted into the
module and shipped as data, so the number on screen has a source that does not depend on
what the reader has installed. This script is how they were made and how they are remade
when CoolProp moves.

    pip install CoolProp
    python scripts/generate_fluid_properties.py

It prints the Python literal block to stdout; replacing the ``TABLES`` dict is a manual
step on purpose -- a table that changes by itself is a table nobody reviews.
"""
from __future__ import annotations

import sys

SPECS = {
    "water": ("Water", 5, 160, 5),
    "meg30": ("INCOMP::MEG[0.3]", -10, 100, 5),
    "oil": ("INCOMP::T66", 0, 200, 10),
}


def main() -> int:
    try:
        import CoolProp
        import CoolProp.CoolProp as CP
    except ImportError:
        print("CoolProp is required to regenerate the tables: pip install CoolProp", file=sys.stderr)
        return 1

    print(f"# CoolProp {CoolProp.__version__}")
    for name, (handle, low, high, step) in SPECS.items():
        print(f'    "{name}": (')
        for temperature in range(low, high + 1, step):
            kelvin = temperature + 273.15
            if name == "water" and temperature >= 100:
                # saturated liquid: the same state Incropera's table A.6 tabulates
                state = ("T", kelvin, "Q", 0)
            else:
                state = ("T", kelvin, "P", 101325)
            density, cp, mu, k = (CP.PropsSI(key, *state, handle) for key in ("D", "C", "V", "L"))
            print(f"        ({temperature:>4.1f}, {density:.3f}, {cp:.1f}, {mu:.4e}, {k:.5f}),")
        print("    ),")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
