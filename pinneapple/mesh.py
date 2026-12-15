"""``pp.mesh``: a discretisation of a domain, and the mesher that produces one.

Two different things share the word "mesh" in this library and both are here, because a user
needs both and confusing them silently is how a solver is handed the wrong one:

``Mesh``
    the container — points and cells, with the exact P1 operators (``gradient``, ``integrate``,
    ``interpolate``) that let a field be differentiated on it. It is ``pinneapple_core.mesh.Mesh``:
    this module is the door, so an object built here is the same class the solvers check for.

``generate_mesh``
    the mesher — gmsh behind a call that takes a primitive name or a geometry file, a sizing
    field, local refinement and boundary layers, and returns the file paths together with a
    quality record for every element (gmsh SICN and gamma, edge ratio). It is
    ``pinneapple_design.geometry.mesh.generate.generate_mesh`` and it writes files; it is not a
    second mesh container.

    import pinneapple as pp

    out = pp.mesh.generate_mesh("box", dimensions=[1, 1, 1], h=0.2)
    print(out["msh"], out["quality"])

A mesher is only as good as its worst element, so the quality record is not optional: a mesh whose
elements are checked is a mesh a result can be trusted on. ``Mesh2D`` / ``Mesh3D`` are the
structured/semi-structured containers the design layer builds on; they are bound here so that
``pp.mesh`` covers what the library actually produces, and not a subset of it.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the names are resolved lazily below; this is what they are
    from pinneapple_core.mesh import Mesh
    from pinneapple_core.mesh_io import check, convert, formats, quality, read, write
    from pinneapple_design.geometry import Mesh2D, Mesh3D, MeshData
    from pinneapple_design.geometry.mesh.generate import generate_mesh

__all__ = [
    "Mesh",
    "generate_mesh",
    "Mesh2D",
    "Mesh3D",
    "MeshData",
    "formats",
    "read",
    "write",
    "convert",
    "quality",
    "check",
]

_EXPORTS = {
    "Mesh": ("pinneapple_core.mesh", "Mesh"),
    "generate_mesh": ("pinneapple_design.geometry.mesh.generate", "generate_mesh"),
    "Mesh2D": ("pinneapple_design.geometry", "Mesh2D"),
    "Mesh3D": ("pinneapple_design.geometry", "Mesh3D"),
    "MeshData": ("pinneapple_design.geometry", "MeshData"),
    # the other direction: a mesh that arrives as a file, and the judgement on whether it is fit to solve on
    "formats": ("pinneapple_core.mesh_io", "formats"),
    "read": ("pinneapple_core.mesh_io", "read"),
    "write": ("pinneapple_core.mesh_io", "write"),
    "convert": ("pinneapple_core.mesh_io", "convert"),
    "quality": ("pinneapple_core.mesh_io", "quality"),
    "check": ("pinneapple_core.mesh_io", "check"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pinneapple.mesh' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
