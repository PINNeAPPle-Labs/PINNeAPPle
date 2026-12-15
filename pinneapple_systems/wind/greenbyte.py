"""The Greenbyte export as a *spec*, so a second farm costs a naming rule and nothing else.

Why this module exists
----------------------
Penmanshiel and Kelmarsh are published by the same operator through the same vendor
export: same CSV dialect, same 10-minute resolution, same ~300 signals, same licence. The
only thing that differs is how a farm names its archives and its machines inside them —
Penmanshiel puts a WT range in the archive name (and skips WT03 for the whole record),
Kelmarsh puts nothing there and numbers every archive 1-6 with the members named
``Turbine_Data_Kelmarsh_<n>_...``.

That difference is a :class:`FarmSpec` and nothing else. Duplicating the parser for a
second farm would have duplicated the part that matters (header detection, canonical
column mapping, the no-imputation rule) to change the part that does not.

Where the spec is used
----------------------
:func:`pinneapple_systems.wind.penmanshiel.read_archive` and
:func:`~pinneapple_systems.wind.penmanshiel.load_farm` take a ``spec`` argument that
defaults to :data:`PENMANSHIEL`, so every existing call is unchanged and a second farm is
one keyword. A streaming reader that wants to refuse to hold an archive in memory takes
the same object; that is how ``bring-your-problem`` reads both farms in one pass.

Adding a farm
-------------
Write the four fields, and check the two that are easy to get wrong:

* ``turbines_in`` must return the ids the archive is *expected* to carry, not the ones it
  happens to contain — a machine that is absent for the whole record has to be absent
  from the expected list too, or its permanent absence is reported as a per-year gap;
* ``member_pattern`` is matched against the CSV member names, which usually carry a
  trailing record number (``..._2017-01-01_1042.csv``) that must not be read as a turbine.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

__all__ = ["FarmSpec", "PENMANSHIEL", "KELMARSH", "greenbyte_spec", "SPECS"]


@dataclass(frozen=True)
class FarmSpec:
    """How one farm names its archives and its turbines inside the export."""

    name: str
    archive_glob: str
    year_pattern: re.Pattern[str]
    member_pattern: re.Pattern[str]
    turbine_format: str
    turbines_in: Callable[[str], list[str]]
    doi: str | None = None

    def year(self, path: str | Path) -> int | None:
        """The year an archive covers, read from its file name."""
        match = self.year_pattern.search(Path(path).name)
        return int(match.group(1)) if match else None

    def turbine(self, member: str) -> str | None:
        """The machine id a CSV member belongs to, or ``None`` if it is not one."""
        match = self.member_pattern.search(Path(member).name)
        return self.turbine_format.format(int(match.group(1))) if match else None

    def turbines(self, archives) -> list[str]:
        """Every id named by a collection of archive paths, sorted and de-duplicated."""
        names: set[str] = set()
        for path in archives:
            names.update(self.turbines_in(Path(path).name))
        return sorted(names)


def _penmanshiel_turbines(name: str) -> list[str]:
    match = re.search(r"SCADA_(\d{4})_WT_?(\d+)-(\d+)", name)
    if not match:
        return []
    lo, hi = int(match.group(2)), int(match.group(3))
    # WT03 is absent from the published record for the whole period, not missing from
    # one year: keeping it in the expected list would report a permanent absence as a
    # per-year data gap.
    return [f"T{n:02d}" for n in range(lo, hi + 1) if n != 3]


def _kelmarsh_turbines(name: str) -> list[str]:
    return [f"K{n:02d}" for n in range(1, 7)] if re.search(r"SCADA_(\d{4})_", name) else []


PENMANSHIEL = FarmSpec(
    name="Penmanshiel",
    archive_glob="Penmanshiel_SCADA_*.zip",
    year_pattern=re.compile(r"SCADA_(\d{4})_WT_?(\d+)-(\d+)"),
    member_pattern=re.compile(r"Penmanshiel[ _](?:WT)?[_-]?(\d{1,2})"),
    turbine_format="T{:02d}",
    turbines_in=_penmanshiel_turbines,
    doi="10.5281/zenodo.16807304",
)

KELMARSH = FarmSpec(
    name="Kelmarsh",
    archive_glob="Kelmarsh_SCADA_*.zip",
    year_pattern=re.compile(r"SCADA_(\d{4})_"),
    member_pattern=re.compile(r"Kelmarsh[ _](\d{1,2})"),
    turbine_format="K{:02d}",
    turbines_in=_kelmarsh_turbines,
    doi="10.5281/zenodo.16807551",
)

#: Every farm this library can read, by name, so a loader can take a string.
SPECS: dict[str, FarmSpec] = {"penmanshiel": PENMANSHIEL, "kelmarsh": KELMARSH}


def greenbyte_spec(name: str) -> FarmSpec:
    """``"kelmarsh"`` -> :data:`KELMARSH`, with the error listing what exists."""
    try:
        return SPECS[str(name).lower()]
    except KeyError:
        raise KeyError(f"unknown Greenbyte farm {name!r}; known: {sorted(SPECS)}") from None
