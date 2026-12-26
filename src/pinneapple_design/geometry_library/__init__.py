"""Geometry library: realistic parametric 3-D geometries for Physics-AI, with the code that regenerates them and
ready-made files.

    import pinneapple as pp
    pp.geometries.list()                                   # every entry
    pp.geometries.info("wind_turbine_nrel5mw")             # dimensions, parameters, relations, sources, uses
    g = pp.geometries.build("wind_turbine_nrel5mw", pitch_deg=5.0)   # -> Geometry (closed bodies, materials)
    g.export("turbine.stl"); g.export("turbine.glb"); g.export("turbine.step")
    g.render("turbine.png")                                # thumbnail (software renderer)
    pp.geometries.load("airliner_a320", format="glb")      # path to the pre-generated file (repo, cache or Hub)
    g.digest()                                             # the body, hashed; a parameter that breaks a documented
                                                           # relation raises before anything is generated

Every entry is in metres in a documented frame, made of closed, outward-oriented bodies, at two levels of detail
(``lod="light"``: committed, ~20k triangles; ``"fine"``: on the Hugging Face Hub). ``build`` with the default
parameters reproduces the stored files (tested). ``Geometry.solid()`` fuses the bodies into one watertight surface
for meshing (``manifold3d``). See ``docs/guides/geometry_library.md`` and ``docs/guides/geometry_constraints.md``.
"""
from __future__ import annotations

import builtins
import builtins as _builtins
from typing import Any

from .core import (
    FRAME_VEHICLE,
    LODS,
    Body,
    Constraint,
    Geometry,
    GeometrySpec,
    Param,
    Source,
    build,
    get_spec,
    names,
    params_hash,
    register,
    summary_table,
)
from .core import info as _parametric_info
from .store import HUB_REPO
from .store import load as _parametric_load


def list(category: str | None = None, *, include_archived: bool = False) -> builtins.list[str]:  # noqa: A001 - the documented API name
    """Names of the library geometries (optionally of one ``category``: aircraft, ground_vehicle, rotorcraft,
    energy, marine, space, thermal, turbomachinery, civil, biomedical)."""
    out = names()
    if category is not None:
        out = [n for n in out if get_spec(n).category == category]
    if include_archived:
        out = sorted(set(out) | set(archived_list(category)))
    return out


def _archived_entries():
    import json
    from pathlib import Path

    p = Path(__file__).with_name("research_archive.json")
    return json.loads(p.read_text()) if p.is_file() else {}


def archived_list(category: str | None = None) -> builtins.list[str]:
    """Original static research geometry/input artifacts, not procedural builder templates."""
    return sorted(n for n,e in _archived_entries().items() if category is None or e["category"] == category)


def info(name: str) -> dict[str, Any]:
    """Procedural geometry metadata, or original archived mesh/input metadata and exact source."""
    entries = _archived_entries()
    if name in entries:
        return {"name": name, **entries[name]}
    return _parametric_info(name)


def load(name: str, format: str | None = None, lod: str = "light", *,
         allow_build: bool = True, allow_download: bool = True):
    """Load a procedural geometry as before, or an exact archived original file.

    Archived entries support only the formats actually generated and recorded. No missing CAD,
    STL, connectivity or finer-resolution geometry is synthesized.
    """
    entries = _archived_entries()
    if name not in entries:
        return _parametric_load(name, format or "stl", lod, allow_build=allow_build, allow_download=allow_download)
    if lod != "light":
        raise ValueError("archived geometry has only its original fixed resolution")
    import hashlib
    import os
    import tempfile
    from pathlib import Path

    from pinneapple_hub.zoo import datasets

    from .store import cache_dir

    e = entries[name]
    fmt = format.lower() if format else next(iter(e["files"]))
    if fmt not in e["files"]:
        raise ValueError(f"{name}: archived formats: {sorted(e['files'])}; no geometry reconstruction")
    member = e["files"][fmt]
    raw = datasets.evidence_member(e["dataset"], member, offline=None if allow_download else True)
    dest = cache_dir() / "archive" / name / fmt / Path(member).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == hashlib.sha256(raw).hexdigest():
        return dest
    fd, tmp = tempfile.mkstemp(prefix="geometry_", dir=dest.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dest


def categories() -> dict[str, builtins.list[str]]:
    cats: dict[str, builtins.list[str]] = {}
    for n in names():
        cats.setdefault(get_spec(n).category, []).append(n)
    return cats


def export(name: str, path: str, fmt: str | None = None, lod: str = "light", **params) -> str:
    """Build ``name`` with ``params`` and write it (format from ``fmt`` or the extension)."""
    return build(name, lod=lod, **params).export(path, fmt)


def render(name: str, path: str | None = None, lod: str = "light", size=(960, 640), **kw: Any):
    """Thumbnail of ``name`` with its default parameters (``kw``: azimuth, elevation, ... and physical
    parameters)."""
    spec = get_spec(name)
    pnames = {p.name for p in spec.params}
    params = {k: v for k, v in kw.items() if k in pnames}
    view = {k: v for k, v in kw.items() if k not in pnames}
    return build(name, lod=lod, **params).render(path, size=size, **view)


def thumbnail(name: str):
    """The committed thumbnail PNG (path), rendering it if absent."""
    from .store import thumbnail_path
    p = thumbnail_path(name)
    if p.exists():
        return p
    import tempfile
    from pathlib import Path
    out = Path(tempfile.mkdtemp()) / f"{name}.png"
    render(name, str(out))
    return out


def export_web(directory: str, **kw: Any) -> dict[str, Any]:
    """Gallery index and thumbnails for the browser (:mod:`pinneapple_design.geometry_library.web`)."""
    from .web import export_web as _export_web
    return _export_web(directory, **kw)


__all__ = ["list", "archived_list", "categories", "info", "build", "load", "export", "render", "thumbnail", "register", "export_web",
           "Geometry",
           "GeometrySpec", "Body", "Param", "Constraint", "Source", "LODS", "FRAME_VEHICLE", "HUB_REPO", "summary_table",
           "get_spec", "params_hash"]
del _builtins
