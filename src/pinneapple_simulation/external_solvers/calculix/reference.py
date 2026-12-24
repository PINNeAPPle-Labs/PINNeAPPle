"""Strict CalculiX reference for the canonical 3-D linear-elastic box.

Only the registered fixed-x-min/loaded-x-max box and constant mapped surface
traction are supported. Nodal loads integrate traction over each boundary
quad (area/4 per corner), rather than distribute the total uniformly across
nodes of different tributary areas. Explicit SI coordinates and displacement
are assumed for the canonical preset. Arbitrary CAD, plane stress, body
forces and nonuniform traction are intentionally not substituted.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pinneapple_physics.pde_environment.presets.tag_geometry import (
    TAG_GEOMETRY_FIXTURES,
    preset_name,
)
from pinneapple_simulation.numerical_solvers.solid_fem import box_mesh

from .frd import read_frd
from .runner import ccx_backend
from .study import FEModel, Material, Static, solve


def run_box_reference(spec, *, n=8, ctx=None, workdir=None, threads=1, max_dofs=30000):
    """Return verified named nodal displacements and solver diagnostics."""
    name = preset_name(spec)
    if (name != "linear_elasticity_3d" or spec.pde.kind != "linear_elasticity"
            or tuple(spec.coords) != ("x", "y", "z") or tuple(spec.fields) != ("ux", "uy", "uz")):
        raise NotImplementedError("CalculiX box reference supports only canonical linear_elasticity_3d")
    if spec.meta.get("facade", {}).get("geometry_ref"):
        raise NotImplementedError("CalculiX canonical box reference does not accept a geometry override")
    fixture = TAG_GEOMETRY_FIXTURES[name]
    if fixture["shape"] != "box" or fixture["tag_faces"] != {"fixed": [("x", "min")], "load": [("x", "max")]}:
        raise NotImplementedError("Unexpected canonical geometry")
    conds = {c.selector.get("tag"): c for c in spec.conditions if c.selector_type == "tag" and isinstance(c.selector, dict)}
    if len(spec.conditions) != 2 or set(conds) != {"fixed", "load"}:
        raise NotImplementedError("Only canonical fixed/load boundary tags supported")
    fixed, load = conds["fixed"], conds["load"]
    if (fixed.kind != "dirichlet" or tuple(fixed.fields) != tuple(spec.fields) or load.kind != "neumann"
            or load.order != 1 or tuple(load.fields) != ("tx", "ty", "tz")
            or load.traction_map != {"tx": "ux", "ty": "uy", "tz": "uz"}):
        raise NotImplementedError("Expected zero displacement clamp and mapped Cartesian traction vector")
    ctx = dict(ctx or {})
    if set(ctx) - {"load_z", "bounds"}:
        raise NotImplementedError("Only canonical load_z/bounds context supported; no body force")
    try:
        params = spec.pde.params
        if set(params) != {"E", "nu", "lambda", "mu"}:
            raise NotImplementedError("Additional elasticity parameters unsupported")
        E, nu = float(params["E"]), float(params["nu"])
        if not (np.isfinite(E) and E > 0 and -1 < nu < .5):
            raise ValueError("Invalid elastic constants")
        lam, mu = E * nu / ((1 + nu)*(1 - 2*nu)), E / (2*(1 + nu))
        if not np.allclose([params["lambda"], params["mu"]], [lam, mu], rtol=1e-10, atol=0):
            raise ValueError("E/nu inconsistent with PDE Lame constants")
        lo = np.array([spec.domain_bounds[c][0] for c in spec.coords], float)
        hi = np.array([spec.domain_bounds[c][1] for c in spec.coords], float)
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing explicit material or geometry bounds") from exc
    d = hi - lo
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(d > 0)):
        raise ValueError("Invalid box bounds")
    cells = np.broadcast_to(np.asarray(n, dtype=float), (3,))
    if not np.isfinite(cells).all() or np.any(cells < 1) or np.any(cells != np.floor(cells)):
        raise ValueError("n must be positive integral cells per axis")
    nx, ny, nz = map(int, cells)
    if 3 * (nx+1) * (ny+1) * (nz+1) > max_dofs or threads < 1:
        raise ValueError("Invalid thread count or box exceeds max_dofs")
    mesh = box_mesh(*d, nx, ny, nz, origin=(lo[0], (lo[1]+hi[1])/2, (lo[2]+hi[2])/2))
    model = FEModel.from_hexmesh(mesh, element="C3D8I")
    model.material = Material(E=E, nu=nu)
    X = model.nodes
    clamp = np.flatnonzero(np.isclose(X[:, 0], lo[0], rtol=0, atol=d[0]*1e-10))
    tips = np.flatnonzero(np.isclose(X[:, 0], hi[0], rtol=0, atol=d[0]*1e-10))
    ctx["bounds"] = spec.domain_bounds
    if not np.all(fixed.values(X[clamp], ctx) == 0):
        raise NotImplementedError("Only zero clamp supported")
    _, _, corners = model.boundary_faces()
    faces = [q for q in corners if np.all(np.isin(q, tips))]
    if len(faces) != ny*nz:
        raise RuntimeError("Loaded face mesh does not cover the canonical x-max surface")
    check = np.vstack([X[tips], np.array([X[q].mean(axis=0) for q in faces])])
    tv = np.asarray(load.values(check, ctx), float)
    if tv.shape != (len(check), 3) or not np.isfinite(tv).all() or not np.all(tv == tv[0]):
        raise NotImplementedError("Only spatially uniform finite traction supported")
    F = np.zeros_like(X)
    area = d[1]*d[2]/(ny*nz)
    for q in faces:
        F[q] += tv[0]*area/4
    if not np.allclose(F.sum(axis=0), tv[0]*d[1]*d[2], rtol=1e-12, atol=1e-12):
        raise RuntimeError("Traction force integration mismatch")
    step = Static(fix=[(clamp, (1, 2, 3))], loads=[(np.array([i]), F[i]) for i in tips])
    if ccx_backend() is None:
        raise NotImplementedError("CalculiX backend unavailable; install ccx")

    def execute(path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise ValueError("workdir must be empty to avoid stale results or overwritten inputs")
        result = solve(model, step, str(path), threads=threads)
        fr = read_frd(str(path / "job.frd"))
        order = np.argsort(fr.node_ids)
        count = len(X)
        if (len(fr.node_ids) != len(np.unique(fr.node_ids)) or len(order) < count
                or not np.array_equal(fr.node_ids[order][:count], np.arange(1, count+1))
                or not np.allclose(fr.coords[order][:count], X, rtol=1e-5, atol=max(d)*1e-7)):
            raise RuntimeError("CalculiX result node identities/coordinates do not match the input mesh")
        U = np.asarray(result.u)
        if U.shape != X.shape or not np.isfinite(U).all():
            raise RuntimeError("Invalid CalculiX displacements")
        return result, U

    if workdir is None:
        with tempfile.TemporaryDirectory(prefix="pinneapple-ccx-") as tmp:
            result, U = execute(tmp)
    else:
        result, U = execute(workdir)
    axes = {c: np.linspace(lo[i], hi[i], int(cells[i])+1) for i, c in enumerate(spec.coords)}
    shape = (nx+1, ny+1, nz+1)
    ref = {"coords": axes, **{f: U[:, i].reshape(shape) for i, f in enumerate(spec.fields)}}
    reactions = result.reactions
    info = {"solver": "calculix", "geometry": "canonical box: fixed x-min / load x-max", "element": model.element,
            "units": "SI: coordinates/displacement m, traction Pa, force N", "cells": [nx, ny, nz],
            "traction_pa": tv[0].tolist(), "applied_force_n": F.sum(axis=0).tolist(),
            **{f"ccx_{k}": v for k, v in result.info.items()}}
    if reactions is None or np.asarray(reactions).shape != X.shape or not np.isfinite(reactions).all():
        raise RuntimeError("CalculiX reference requires finite nodal reactions to check equilibrium")
    info["clamp_reaction_n"] = reactions[clamp].sum(axis=0).tolist()
    info["force_balance_relative"] = float(np.linalg.norm(reactions[clamp].sum(axis=0) + F.sum(axis=0))
                                           / max(np.linalg.norm(F.sum(axis=0)), 1e-30))
    if info["force_balance_relative"] > 1e-4:
        raise RuntimeError("CalculiX reaction balance exceeds the reference tolerance")
    return ref, info
