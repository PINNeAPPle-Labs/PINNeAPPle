"""Unified discovery facade over existing equation and problem registries.

Catalog status is historical evidence metadata, not a fresh validation.
No solver compatibility is inferred from a shared equation name.
"""
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Entry:
    id: str
    name: str
    kind: str
    source: tuple[str, ...]
    equations: tuple[str, ...] = ()
    status: str = "unknown"

def inventory(kind: Optional[str] = None) -> list[Entry]:
    from pinneapple_catalog.methods import list_methods, method_status
    from pinneapple_physics.pde_environment import list_presets
    from pinneapple_presets import names
    status = method_status()
    rows = [Entry(m.id, m.name, m.category, m.code, m.equations,
                  status.get(m.id, {}).get("status", "unknown"))
            for m in list_methods()]
    links = {m.name.split(": ", 1)[-1]: m.equations for m in list_methods("problem")}
    rows.extend(Entry("pde:"+n, n, "pde_preset",
                      ("pinneapple_physics.pde_environment",), links.get(n, ()))
                for n in list_presets())
    rows.extend(Entry("industrial:"+n, n, "industrial_preset",
                      ("pinneapple_presets",)) for n in names())
    return [r for r in rows if kind is None or r.kind == kind]

def search(query: str, kind: Optional[str] = None) -> list[Entry]:
    q = query.casefold()
    return [r for r in inventory(kind) if q in (r.id+" "+r.name).casefold()]

def load_problem(identifier: str, **parameters):
    """Load a native problem; preserve its existing execution contract."""
    from pinneapple_physics.physical_problem import PhysicalProblem
    if identifier.startswith("pde:"):
        return PhysicalProblem.from_preset(identifier[4:], **parameters)
    if identifier.startswith("industrial:"):
        if parameters:
            raise TypeError("Pass industrial parameters to preset.run(), not load_problem()")
        from pinneapple_presets import load
        return load(identifier[11:])
    raise ValueError("Use a pde: or industrial: identifier from inventory()")
