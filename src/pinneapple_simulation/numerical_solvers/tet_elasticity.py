"""Native small-strain regional 3D tetrahedral FEM for ordinary continuum mechanics.

Uses the existing PINNeAPPle TetMesh and shape/quadrature/boundary primitives,
with strict mesh/load checks, segmented materials and chunked sparse assembly.
No contact, plasticity, fracture, geometric nonlinearity or qualification.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as spla

from pinneapple_simulation.immersed.bcs import (
    Displacement,
    Force,
    Pressure,
    Traction,
    _arity,
    evaluate,
)
from pinneapple_simulation.immersed.elasticity import _traction, elasticity_matrix

from .tet_fem import (
    _EDGES,
    _FACES,
    TetMesh,
    _Bmat,
    _faces,
    _rule,
    _scatter,
    dshape,
    shape,
)


@dataclass(frozen=True)
class ElasticMaterial:
    """Isotropic small-strain elastic material in SI units."""

    E: float
    nu: float

    def __post_init__(self):
        if not np.isfinite([self.E, self.nu]).all() or self.E <= 0 or not -1 < self.nu < 0.5:
            raise ValueError("material requires finite E > 0 Pa and -1 < nu < 0.5")


@dataclass
class RegionalElasticityResult:
    mesh: TetMesh
    regions: np.ndarray
    displacement: np.ndarray
    reactions: np.ndarray
    applied_loads: np.ndarray
    quadrature_coordinates: np.ndarray
    quadrature_weights: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    diagnostics: dict[str, Any]

    @property
    def von_mises(self):
        s = self.stress
        return np.sqrt(
            0.5
            * (
                (s[..., 0] - s[..., 1]) ** 2
                + (s[..., 1] - s[..., 2]) ** 2
                + (s[..., 2] - s[..., 0]) ** 2
            )
            + 3 * np.sum(s[..., 3:] ** 2, axis=-1)
        )

    def nodal_sample(self):
        """Nodal displacement/reactions only. No fabricated pointwise stress labels."""
        from pinneapple_data.physical_sample import PhysicalSample

        return PhysicalSample(
            state={
                "displacement": self.displacement,
                "reaction": self.reactions,
                "applied_load": self.applied_loads,
            },
            domain={
                "type": "mesh",
                "location": "nodal",
                "coords": {"coordinates": self.mesh.nodes},
            },
            schema={"units": {"displacement": "m", "reaction": "N", "applied_load": "N"}},
            provenance={
                "source": "native_regional_tet_elasticity",
                "solver_status": "completed",
                "element_order": self.mesh.order,
            },
            extras={
                "connectivity": self.mesh.tets,
                "element_regions": self.regions,
                "diagnostics": self.diagnostics,
            },
        )

    def quadrature_sample(self):
        """Element-local integration data; never average across material jumps."""
        from pinneapple_data.physical_sample import PhysicalSample

        return PhysicalSample(
            state={
                "strain": self.strain,
                "stress": self.stress,
                "von_mises": self.von_mises,
            },
            domain={
                "type": "quadrature",
                "location": "element_quadrature",
                "coords": {"coordinates": self.quadrature_coordinates},
            },
            schema={
                "units": {"strain": "1", "stress": "Pa", "von_mises": "Pa"},
                "voigt": ["xx", "yy", "zz", "xy", "yz", "zx"],
                "strain_shear": "engineering",
            },
            provenance={
                "source": "native_regional_tet_elasticity",
                "solver_status": "completed",
                "element_order": self.mesh.order,
            },
            extras={
                "weights_m3": self.quadrature_weights,
                "element_regions": self.regions,
                "diagnostics": self.diagnostics,
            },
        )


def _validated_mesh(mesh):
    nodes = np.asarray(mesh.nodes, dtype=float)
    raw = np.asarray(mesh.tets)
    if mesh.order not in (1, 2) or nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes):
        raise ValueError("expected nonempty 3D P1 or P2 TetMesh")
    width = 4 if mesh.order == 1 else 10
    if raw.ndim != 2 or raw.shape[1] != width or not len(raw) or raw.dtype.kind not in "iu":
        raise ValueError("tet connectivity must contain positional integer P1/P2 node indices")
    if not np.isfinite(nodes).all() or raw.min() < 0 or raw.max() >= len(nodes):
        raise ValueError("mesh has nonfinite coordinates or out-of-range connectivity")
    cells = raw.astype(np.int64, copy=True)
    if np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
        raise ValueError("mesh cell repeats a node")
    if len(np.unique(cells)) != len(nodes):
        raise ValueError("mesh contains unreferenced nodes")
    corners = cells[:, :4]
    if len(np.unique(np.sort(corners, axis=1), axis=0)) != len(cells):
        raise ValueError("duplicate tetrahedra")
    faces = corners[:, _FACES].reshape(-1, 3)
    keys = np.sort(faces, axis=1)
    _, face_ids, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2:
        raise ValueError("nonmanifold tetrahedral face")
    # Positive oriented tets sharing a face have opposite local winding.
    parity = (
        (faces[:, 0] > faces[:, 1]).astype(int)
        + (faces[:, 0] > faces[:, 2]).astype(int)
        + (faces[:, 1] > faces[:, 2]).astype(int)
    ) % 2
    owners = np.argsort(face_ids).ravel()
    offsets = np.cumsum(np.r_[0, counts[:-1]])
    pairs = offsets[counts == 2]
    first, second = owners[pairs], owners[pairs + 1]
    if np.any(parity[first] == parity[second]):
        raise ValueError("shared tetrahedral face has inconsistent orientation")
    if mesh.order == 2:
        edge_to_mid, mid_to_edge = {}, {}
        corner_ids = set(corners.ravel())
        for cell in cells:
            for k, (a, b) in enumerate(_EDGES):
                edge = tuple(sorted((int(cell[a]), int(cell[b]))))
                mid = int(cell[4 + k])
                if (
                    mid in corner_ids
                    or edge_to_mid.setdefault(edge, mid) != mid
                    or mid_to_edge.setdefault(mid, edge) != edge
                ):
                    raise ValueError("nonconforming P2 edge-node connectivity")
    # A continuum component is connected by faces. A merely edge/point
    # touching assembly would have unconstrained mechanisms or require a
    # contact law; reject that ambiguous mesh rather than merge its DOFs.
    graph = sparse.coo_matrix(
        (np.ones(len(first)), (first // 4, second // 4)), shape=(len(cells), len(cells))
    )
    ncomp, cell_labels = csgraph.connected_components(graph, directed=False)
    labels = np.full(len(nodes), -1, dtype=int)
    for cell, label in zip(cells, cell_labels, strict=True):
        if np.any((labels[cell] != -1) & (labels[cell] != label)):
            raise ValueError("tetrahedral components touch only at nodes or edges")
        labels[cell] = label
    return TetMesh(nodes.copy(), cells, mesh.order, mesh.meshing_s, dict(mesh.info)), ncomp, labels


def _material_table(region_ids, materials, m):
    raw = np.asarray(region_ids)
    if raw.shape != (m,) or raw.dtype.kind not in "iu":
        raise ValueError("region_ids must be one integer label per tetrahedron")
    if not isinstance(materials, Mapping):
        raise TypeError("materials must map explicit region labels to ElasticMaterial")
    for label in np.unique(raw):
        if int(label) not in materials or not isinstance(materials[int(label)], ElasticMaterial):
            raise ValueError(f"missing ElasticMaterial for region {label}")
    keys, inverse = np.unique(raw, return_inverse=True)
    D = np.stack([elasticity_matrix(materials[int(k)].E, materials[int(k)].nu, 3) for k in keys])
    return raw.copy(), D, inverse


def _quadrature(mesh, sl, lam, ref_w, shape_table, deriv):
    X = mesh.nodes[mesh.tets[sl]]
    J = np.einsum("mbi,qbj->mqij", X, deriv)
    det = np.linalg.det(J)
    den = np.prod(np.linalg.norm(J, axis=2), axis=-1)
    scaled = np.divide(det, den, out=np.full_like(det, -np.inf), where=den > 0)
    if not np.isfinite(scaled).all() or np.any(det <= 0) or np.any(scaled < 1e-12):
        raise ValueError("nonpositive, reversed or degenerate sampled tetrahedral Jacobian")
    G = np.einsum("qbj,mqji->mqbi", deriv, np.linalg.inv(J))
    points = np.einsum("qb,mbi->mqi", shape_table, X)
    return (
        _Bmat(G),
        det * ref_w[None, :] / 6,
        points,
        float(scaled.min()),
        float(det.min()),
    )


def _check_mapping_samples(mesh, sl):
    # Vertices and edges supplement integration-point tests for curved P2 maps,
    # but do not constitute a global positivity proof between samples.
    lam = np.eye(4)
    if mesh.order == 2:
        lam = np.vstack(
            [
                lam,
                (lam[[a for a, b in _EDGES]] + lam[[b for a, b in _EDGES]]) / 2,
                np.full((1, 4), 0.25),
            ]
        )
    _, _, _, scaled, det = _quadrature(
        mesh,
        sl,
        lam,
        np.ones(len(lam)),
        shape(mesh.order, lam),
        dshape(mesh.order, lam),
    )
    return scaled, det


def _boundary(mesh, bcs, nodal_constraints, nodal_loads):
    n = mesh.n_nodes
    load = np.zeros((n, 3))
    fixed = {}
    if nodal_loads is not None:
        v = np.asarray(nodal_loads, float)
        if v.shape != (n, 3) or not np.isfinite(v).all():
            raise ValueError("nodal_loads must be finite (n_nodes,3) forces in N")
        load += v

    def prescribe(dof, value):
        if (
            isinstance(dof, (bool, np.bool_))
            or not isinstance(dof, (int, np.integer))
            or dof < 0
            or dof >= 3 * n
        ):
            raise ValueError("invalid positional nodal displacement DOF")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("nonfinite prescribed displacement")
        if dof in fixed and not np.isclose(fixed[dof], value, rtol=1e-10, atol=1e-14):
            raise ValueError(f"conflicting prescribed displacement at DOF {dof}")
        fixed[int(dof)] = value

    for dof, value in (nodal_constraints or {}).items():
        prescribe(dof, value)
    F = _faces(mesh, nq=3 if mesh.order == 1 else 4)
    if (
        not np.isfinite(F.w).all()
        or np.any(F.w <= 0)
        or not np.isfinite(F.n).all()
        or not np.allclose(np.linalg.norm(F.n, axis=-1), 1.0, rtol=1e-10, atol=1e-10)
    ):
        raise ValueError("nonpositive or nonfinite sampled boundary face geometry")
    centers = F.X.mean(axis=1)
    normals = F.n.mean(axis=1)
    norm = np.linalg.norm(normals, axis=1)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("invalid sampled outward boundary normals")
    normals /= norm[:, None]
    counts = []
    for bc in bcs:
        if not isinstance(bc, (Displacement, Traction, Pressure, Force)):
            raise TypeError("unsupported elasticity boundary condition")
        mask = (
            np.ones(len(centers), dtype=bool)
            if bc.where is None
            else np.asarray(
                bc.where(centers, normals) if _arity(bc.where) >= 2 else bc.where(centers)
            )
        )
        if mask.dtype.kind != "b":
            raise ValueError("boundary selector must return a Boolean mask")
        chosen = np.flatnonzero(np.broadcast_to(mask, (len(centers),)))
        if not len(chosen):
            raise ValueError(f"{type(bc).__name__} selector matched no boundary face")
        fn = F.nodes[chosen]
        counts.append({"condition": type(bc).__name__, "faces": len(chosen)})
        if isinstance(bc, Displacement):
            comps = tuple(range(3) if bc.components is None else bc.components)
            if (
                not comps
                or len(set(comps)) != len(comps)
                or not all(isinstance(k, (int, np.integer)) and 0 <= k < 3 for k in comps)
            ):
                raise ValueError("invalid displacement components")
            ids = np.unique(fn)
            # Area-weighted outward normals, shared nodes get a deterministic average.
            area = F.w[chosen].sum(axis=1)
            node_normal = np.zeros((n, 3))
            for col in range(fn.shape[1]):
                np.add.at(node_normal, fn[:, col], normals[chosen] * area[:, None])
            nn = node_normal[ids]
            nn /= np.maximum(np.linalg.norm(nn, axis=1)[:, None], np.finfo(float).tiny)
            values = evaluate(bc.value, mesh.nodes[ids], nn, shape=(3,))
            for node, value in zip(ids, values, strict=True):
                for comp in comps:
                    prescribe(int(3 * node + comp), value[comp])
        else:
            X = F.X[chosen].reshape(-1, 3)
            normals_q = F.n[chosen].reshape(-1, 3)
            w = F.w[chosen]
            if isinstance(bc, Force) and (
                np.shape(bc.total) != (3,) or not np.isfinite(bc.total).all()
            ):
                raise ValueError("total face force must be a finite 3-vector")
            tr = _traction(bc, X, normals_q, w.ravel(), 3).reshape(w.shape + (3,))
            if not np.isfinite(tr).all():
                raise ValueError("nonfinite surface traction")
            local = np.einsum("fqc,fq,qb->fbc", tr, w, F.N)
            np.add.at(load, fn.ravel(), local.reshape(-1, 3))
    return load, fixed, counts


def _check_rigid_modes(mesh, ncomp, labels, fixed):
    for c in range(ncomp):
        ids = np.flatnonzero(labels == c)
        x = mesh.nodes[ids] - mesh.nodes[ids].mean(axis=0)
        x /= max(float(np.linalg.norm(x, axis=1).max()), np.finfo(float).tiny)
        modes = np.zeros((len(ids), 3, 6))
        modes[:, :, :3] = np.eye(3)
        for k, e in enumerate(np.eye(3)):
            modes[:, :, 3 + k] = np.cross(e, x)
        dofs = (ids[:, None] * 3 + np.arange(3)).ravel()
        constrained = np.array([int(d) in fixed for d in dofs])
        if constrained.sum() < 6 or np.linalg.matrix_rank(modes.reshape(-1, 6)[constrained]) < 6:
            raise ValueError(f"unconstrained rigid body modes in mesh component {c}")


def solve_elasticity_regions(
    mesh: TetMesh,
    region_ids,
    materials: Mapping[int, ElasticMaterial],
    *,
    bcs: Sequence = (),
    body_force=None,
    nodal_constraints: Mapping[int, float] | None = None,
    nodal_loads=None,
    solver="direct",
    quadrature_order=None,
    chunk_size=256,
    tolerance=1e-8,
    maxiter=10000,
):
    """Native static P1/P2 3D linear elasticity with explicit material regions.

    SI: nodes m, E/traction Pa, body force N/m³, nodal load N, displacement m.
    Boundary selectors operate on native boundary-face centroids; displacement
    components can overlap if values agree, and explicit surface loads add.
    No automatic solver fallback. The checked Jacobian positivity is sampled.
    """
    if solver not in ("direct", "cg") or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("solver must be direct or cg and chunk_size positive")
    if (
        not np.isfinite(tolerance)
        or not 0 < tolerance <= 1e-3
        or not isinstance(maxiter, int)
        or maxiter < 1
    ):
        raise ValueError("invalid linear solver tolerance or maxiter")
    mesh, ncomp, labels = _validated_mesh(mesh)
    n, m = mesh.n_nodes, len(mesh.tets)
    regions, D, inverse = _material_table(region_ids, materials, m)
    q = (2 if mesh.order == 1 else 3) if quadrature_order is None else quadrature_order
    if not isinstance(q, int) or q < (2 if mesh.order == 1 else 3) or q > 6:
        raise ValueError("quadrature order too low for element type or above supported bound")
    lam, w = _rule(3, q)
    N, deriv = shape(mesh.order, lam), dshape(mesh.order, lam)
    conn = (mesh.tets[:, :, None] * 3 + np.arange(3)).reshape(m, -1)
    loads, fixed, selected = _boundary(mesh, bcs, nodal_constraints, nodal_loads)
    _check_rigid_modes(mesh, ncomp, labels, fixed)
    f = loads.ravel().copy()
    A = sparse.csr_matrix((3 * n, 3 * n))
    minscaled, mindet = np.inf, np.inf
    for start in range(0, m, chunk_size):
        sl = slice(start, min(start + chunk_size, m))
        B, W, X, scaled, det = _quadrature(mesh, sl, lam, w, N, deriv)
        extra_scaled, extra_det = _check_mapping_samples(mesh, sl)
        minscaled = min(minscaled, scaled, extra_scaled)
        mindet = min(mindet, det, extra_det)
        DB = np.einsum("mij,mqjk->mqik", D[inverse[sl]], B, optimize=True)
        Ke = np.einsum("mqvi,mqvj,mq->mij", B, DB, W, optimize=True)
        A = A + _scatter(conn[sl], Ke, 3 * n)
        if body_force is not None:
            bf = evaluate(body_force, X.reshape(-1, 3), shape=(3,)).reshape(X.shape)
            if not np.isfinite(bf).all():
                raise ValueError("nonfinite body force")
            f += np.bincount(
                conn[sl].ravel(),
                np.einsum("mqc,mq,qb->mbc", bf, W, N).ravel(),
                minlength=3 * n,
            )
    if not np.isfinite(A.data).all() or not np.isfinite(f).all():
        raise ValueError("nonfinite assembled system")
    idx = np.array(sorted(fixed), dtype=np.int64)
    free = np.setdiff1d(np.arange(3 * n), idx)
    U = np.zeros(3 * n)
    U[idx] = [fixed[k] for k in idx]
    iterations = 0
    if len(free):
        Af = A[free][:, free].tocsr()
        rhs = f[free] - A[free][:, idx] @ U[idx]
        if solver == "direct":
            with warnings.catch_warnings():
                warnings.simplefilter("error", spla.MatrixRankWarning)
                try:
                    U[free] = spla.spsolve(Af.tocsc(), rhs)
                except spla.MatrixRankWarning as exc:
                    raise RuntimeError("singular elastic stiffness") from exc
        else:
            d = Af.diagonal()
            if np.any(d <= 0):
                raise RuntimeError("nonpositive CG diagonal")
            history = []
            U[free], flag = spla.cg(
                Af,
                rhs,
                rtol=tolerance,
                atol=0,
                maxiter=maxiter,
                M=sparse.diags(1 / d),
                callback=lambda _: history.append(1),
            )
            iterations = len(history)
            if flag != 0:
                raise RuntimeError(f"elastic CG failed (flag={flag})")
    if not np.isfinite(U).all():
        raise RuntimeError("nonfinite displacement from native sparse solve")
    r = A @ U - f
    reaction = np.zeros_like(r)
    reaction[idx] = r[idx]
    force_scale = max(float(np.linalg.norm(f) + np.linalg.norm(reaction)), np.finfo(float).tiny)
    free_relative = float(np.linalg.norm(r[free]) / force_scale)
    if not np.isfinite(free_relative) or free_relative > max(10 * tolerance, 1e-10):
        raise RuntimeError("elastic sparse solve residual exceeds tolerance")
    strains = []
    stresses = []
    coords = []
    weights = []
    for start in range(0, m, chunk_size):
        sl = slice(start, min(start + chunk_size, m))
        B, W, X, _, _ = _quadrature(mesh, sl, lam, w, N, deriv)
        e = np.einsum("mqij,mj->mqi", B, U[conn[sl]])
        s = np.einsum("mij,mqj->mqi", D[inverse[sl]], e)
        strains.append(e)
        stresses.append(s)
        coords.append(X)
        weights.append(W)
    e, s, X, W = (np.concatenate(v) for v in (strains, stresses, coords, weights))
    energy = float(0.5 * np.sum(W * np.sum(e * s, axis=-1)))
    elastic_work = float(0.5 * U @ (A @ U))
    external_work = float(0.5 * U @ (f + reaction))
    forces = (f + reaction).reshape(n, 3)
    total_scale = max(
        float(
            np.linalg.norm(f.reshape(n, 3), axis=1).sum()
            + np.linalg.norm(reaction.reshape(n, 3), axis=1).sum()
        ),
        np.finfo(float).tiny,
    )
    center = mesh.nodes.mean(axis=0)
    size = max(float(np.linalg.norm(mesh.nodes - center, axis=1).max()), np.finfo(float).tiny)
    energy_scale = max(abs(energy), abs(external_work), abs(elastic_work), np.finfo(float).tiny)
    diagnostics = {
        "solver": solver,
        "iterations": iterations,
        "elements": m,
        "nodes": n,
        "free_dofs": len(free),
        "components": ncomp,
        "quadrature_order": q,
        "min_sampled_determinant": mindet,
        "min_sampled_scaled_jacobian": minscaled,
        "volume_m3": float(W.sum()),
        "boundary_conditions": selected,
        "free_residual_relative": free_relative,
        "applied_force_N": f.reshape(n, 3).sum(axis=0).tolist(),
        "reaction_force_N": reaction.reshape(n, 3).sum(axis=0).tolist(),
        "force_balance_relative": float(np.linalg.norm(forces.sum(axis=0)) / total_scale),
        "moment_balance_relative": float(
            np.linalg.norm(np.cross(mesh.nodes - center, forces).sum(axis=0)) / (total_scale * size)
        ),
        "strain_energy_J": energy,
        "elastic_work_J": elastic_work,
        "external_work_J": external_work,
        "quadrature_energy_relative": float(abs(energy - elastic_work) / energy_scale),
        "work_balance_relative": float(abs(energy - external_work) / energy_scale),
        "units": {
            "coordinates": "m",
            "displacement": "m",
            "stress": "Pa",
            "strain": "1",
            "reaction": "N",
        },
        "scope": "small-strain isotropic static elasticity, sampled Jacobian validity only",
    }
    if (
        not all(np.isfinite(x).all() for x in (e, s, X, W))
        or not np.isfinite([energy, external_work, elastic_work]).all()
    ):
        raise RuntimeError("nonfinite recovered finite-element fields")
    return RegionalElasticityResult(
        mesh,
        regions,
        U.reshape(n, 3),
        reaction.reshape(n, 3),
        f.reshape(n, 3),
        X,
        W,
        e,
        s,
        diagnostics,
    )


__all__ = ["ElasticMaterial", "RegionalElasticityResult", "solve_elasticity_regions"]
