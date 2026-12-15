"""Pair files by explicit case keys, never by directory ordering."""

from glob import glob
from pathlib import Path

from .case_manifest import Case


def discover(geometry, simulations, *, geometry_key=None, simulation_key=None):
    def index(pattern, key):
        paths = sorted(
            Path(p).resolve() for p in glob(str(pattern), recursive=True) if Path(p).is_file()
        )
        result = {}
        for path in paths:
            name = key(path) if key else path.stem
            if not isinstance(name, str) or not name.strip() or name in result:
                raise ValueError(f"Invalid or ambiguous pairing key: {name}")
            result[name] = path
        if not result:
            raise ValueError(f"No files matched {pattern}")
        return result

    cad = index(geometry, geometry_key)
    sim = index(simulations, simulation_key)
    if cad.keys() != sim.keys():
        raise ValueError(
            f"Unmatched CAD keys: {sorted(cad.keys() - sim.keys())}; unmatched simulation keys: {sorted(sim.keys() - cad.keys())}"
        )
    return tuple(Case(k, k, cad[k], sim[k]) for k in sorted(cad))
