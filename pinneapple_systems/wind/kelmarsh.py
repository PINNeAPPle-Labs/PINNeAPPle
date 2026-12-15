"""The second farm: Kelmarsh, read through the Greenbyte spec and the Penmanshiel reader.

Why a second farm at all
------------------------
One farm cannot separate "this is how Senvion MM82s in the Scottish Borders lose energy to
their own wakes" from "this is what a wake model does". Kelmarsh is the closest available
control: same operator (Cubico), same vendor export (Greenbyte), same signal names, same
10-minute resolution, published under the same licence, and a different machine (Senvion
MM92, 92 m rotor) on a different layout (6 turbines, one row) in a different wind climate.
Anything that holds on both is a statement about the model; anything that holds on only
one is a statement about Penmanshiel.

What this module adds is a **spec and a layout**, not a pipeline: the parse, the
canonicalisation and the quality rules are the Penmanshiel ones. The turbine table needs a
small translation because the published CSV names the machines ``Kelmarsh 1``..``Kelmarsh
6`` while the SCADA members and every downstream tool call them ``K01``..``K06``.

The layout is not optional for this farm: at six machines in one row, the layout *is* the
farm, and a wake model given the wrong row direction or the wrong spacing is a different
model. So the table is read from the published CSV rather than typed in.

Data: *Kelmarsh wind farm data*, Cubico Sustainable Investments via Greenbyte,
doi:10.5281/zenodo.16807551, CC-BY-4.0.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .greenbyte import KELMARSH

__all__ = [
    "KELMARSH",
    "KELMARSH_DOI",
    "KELMARSH_TURBINES",
    "LAYOUT_FILE",
    "layout_and_spec",
    "load_farm",
    "static_layout",
]

KELMARSH_DOI = "10.5281/zenodo.16807551"
KELMARSH_TURBINES = tuple(f"K{n:02d}" for n in range(1, 7))

#: The published static table this module reads.
LAYOUT_FILE = "Kelmarsh_WT_static.csv"


def static_layout(raw_dir: str | Path):
    """The published turbine table as a :class:`WindFarmLayout` named K01..K06.

    The CSV carries the same columns as the Penmanshiel one, which is why
    ``WindFarmLayout.from_rows`` can read it directly -- the only difference is the
    turbine identifier, translated here so it matches the SCADA member names.
    """
    from .layout import WindFarmLayout

    path = Path(raw_dir) / LAYOUT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- download {LAYOUT_FILE} from doi:{KELMARSH_DOI}")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("Alternative Title") or "").strip()]
    for row in rows:
        match = re.search(r"(\d+)", row["Alternative Title"])
        if not match:
            raise ValueError(f"cannot read a turbine number from {row['Alternative Title']!r}")
        row["Alternative Title"] = f"K{int(match.group(1)):02d}"
    return WindFarmLayout.from_rows("Kelmarsh", rows)


def layout_and_spec():
    """The ``(spec, layout)`` pair a loader needs to read this farm."""
    return KELMARSH, static_layout


def load_farm(raw_dir: str | Path, turbines=None, years=None, *, cache_dir=None):
    """Kelmarsh's SCADA through the Penmanshiel reader, with this farm's spec.

    A thin alias rather than a second implementation: :func:`pinneapple_systems.wind.
    penmanshiel.load_farm` with ``spec=KELMARSH`` *is* the reader, and a copy here would
    be the duplicate this module exists to avoid.
    """
    from .penmanshiel import load_farm as _load_greenbyte_farm

    return _load_greenbyte_farm(raw_dir, turbines, years, cache_dir=cache_dir, spec=KELMARSH)
