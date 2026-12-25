"""Stationary civil laboratory duct with a finite-span blunt rectangular coupon.

Stokes regime only, constant properties, face-staggered Cartesian finite volume.
A passive generic rectangular specimen is used, not an airfoil or aircraft;
no forces, flight characteristics, optimization or turbulence predictions.
Coordinates and algebra are nondimensionalized by duct length and inlet speed.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Steady creeping incompressible flow in a stationary laboratory duct around "
    "a fixed axis-aligned rectangular coupon, no airborne system, moving part, "
    "airfoil, turbulence, aerodynamic performance or experimental qualification."
)


@dataclass(frozen=True)
class DuctCouponConfig:
    length_m: float = 0.12
    height_m: float = 0.08
    width_m: float = 0.09
    inlet_speed_m_s: float = 0.001
    density_kg_m3: float = 1000.0
    viscosity_pa_s: float = 2.0
    nx: int = 12
    ny: int = 8
    nz: int = 8
    specimen: bool = True

    def validate(self):
        vals = (
            self.length_m,
            self.height_m,
            self.width_m,
            self.inlet_speed_m_s,
            self.density_kg_m3,
            self.viscosity_pa_s,
        )
        if not all(np.isfinite(v) and v > 0 for v in vals):
            raise ValueError("Positive finite dimensions and properties required")
        if not (
            0.4 <= self.height_m / self.length_m <= 1.2
            and 0.4 <= self.width_m / self.length_m <= 1.2
        ):
            raise ValueError("Outside laboratory duct aspect-ratio scope")
        if self.density_kg_m3 * self.inlet_speed_m_s * self.length_m / self.viscosity_pa_s > 0.1:
            raise ValueError("Creeping-flow scope requires Re <= 0.1")
        if any(type(k) is not int for k in (self.nx, self.ny, self.nz)):
            raise ValueError("Integer mesh required")
        if self.nx < 6 or self.nx % 6 or self.ny < 4 or self.ny % 4 or self.nz < 4 or self.nz % 4:
            raise ValueError("Mesh must exactly resolve the aligned coupon faces")
        if self.nx * self.ny * self.nz > 24000:
            raise ValueError("Research reference mesh size cap")


def _setup(c):
    c.validate()
    dims = np.array([c.nx, c.ny, c.nz])
    extent = np.array([1.0, c.height_m / c.length_m, c.width_m / c.length_m])
    h = extent / dims
    fluid = np.ones(tuple(dims), bool)
    if c.specimen:
        fluid[c.nx // 3 : c.nx // 2, c.ny // 4 : 3 * c.ny // 4, c.nz // 4 : 3 * c.nz // 4] = False
    return dims, extent, h, fluid


def _inlet(y, z, extent):
    return np.sin(np.pi * y / extent[1]) * np.sin(np.pi * z / extent[2])


def _assemble(c, manufactured=False):
    dims, extent, h, fluid = _setup(c)
    if manufactured and c.specimen:
        raise ValueError("Manufactured limit has no specimen")
    cell_id = np.full(tuple(dims), -1, int)
    cell_id[fluid] = np.arange(np.count_nonzero(fluid))
    maps = []
    prescribed = []
    locs = []
    total = 0
    for d in range(3):
        shape = dims.copy()
        shape[d] += 1
        ids = np.full(tuple(shape), -2, int)  # inactive: no adjacent liquid
        known = np.zeros(tuple(shape))
        positions = []
        for j in np.ndindex(tuple(shape)):
            a = np.array(j)
            b = a.copy()
            b[d] -= 1
            has_a = np.all(a < dims) and fluid[tuple(a)]
            has_b = np.all(b >= 0) and fluid[tuple(b)]
            if has_a and has_b:
                ids[j] = total
                total += 1
                x = (np.array(j) + 0.5) * h
                x[d] -= 0.5 * h[d]
                positions.append((j, x))
            elif has_a or has_b:
                ids[j] = -1
                if d == 0 and (j[0] == 0 or j[0] == dims[0]):
                    known[j] = _inlet((j[1] + 0.5) * h[1], (j[2] + 0.5) * h[2], extent)
        maps.append(ids)
        prescribed.append(known)
        locs.append(positions)

    rows = []
    cols = []
    data = []
    rhs = np.zeros(total)
    boundary = []
    for d, (ids, known, positions) in enumerate(zip(maps, prescribed, locs, strict=True)):
        for j, x in positions:
            row = ids[j]
            diag = 0.0
            if manufactured and d == 0:
                rhs[row] = (np.pi**2 / extent[1] ** 2 + np.pi**2 / extent[2] ** 2) * _inlet(
                    x[1], x[2], extent
                )
            for k in range(3):
                for sign in (-1, 1):
                    nb = np.array(j)
                    nb[k] += sign
                    val = 1 / h[k] ** 2
                    inside = np.all(nb >= 0) and np.all(nb < np.array(ids.shape))
                    ij = tuple(nb)
                    code = ids[ij] if inside else -2
                    if code >= 0:
                        diag += val
                        rows.append(row)
                        cols.append(code)
                        data.append(-val)
                    elif code == -1:
                        diag += val
                        rhs[row] += val * known[ij]
                        boundary.append((row, val, known[ij]))
                    else:
                        # A tangential wall is halfway between face centres.
                        # The reflected Dirichlet ghost gives doubled conductance.
                        diag += 2 * val
                        boundary.append((row, 2 * val, 0.0))
            rows.append(row)
            cols.append(row)
            data.append(diag)
    K = sparse.coo_matrix((data, (rows, cols)), shape=(total, total)).tocsr()

    dr = []
    dc = []
    dv = []
    bflux = np.zeros(np.count_nonzero(fluid))
    for j in zip(*np.where(fluid), strict=True):
        row = cell_id[j]
        for d in range(3):
            for side, sign in ((0, -1), (1, 1)):
                f = list(j)
                f[d] += side
                f = tuple(f)
                code = maps[d][f]
                if code >= 0:
                    dr.append(row)
                    dc.append(code)
                    dv.append(sign / h[d])
                else:
                    if code != -1:
                        raise RuntimeError("Invalid connected face")
                    bflux[row] += sign / h[d] * prescribed[d][f]
    D = sparse.coo_matrix((dv, (dr, dc)), shape=(len(bflux), total)).tocsr()
    return dims, extent, h, fluid, maps, prescribed, K, D, rhs, bflux, np.asarray(boundary)


def solve(c=DuctCouponConfig(), *, manufactured=False):
    _, _, h, fluid, maps, known, K, D, rhs, bflux, _ = _assemble(c, manufactured)
    # Exact pressure gauge: one redundant continuity row removed, then mean zero.
    d = D[1:]
    A = sparse.bmat([[K, -d.T], [-d, None]], format="csc")
    sol = spsolve(A, np.r_[rhs, bflux[1:]])
    if not np.all(np.isfinite(sol)):
        raise RuntimeError("Nonfinite Stokes solution")
    u = sol[: K.shape[0]]
    p = np.r_[0.0, sol[K.shape[0] :]]
    p -= p.mean()
    faces = []
    for ids, v in zip(maps, known, strict=True):
        out = v.copy()
        active = ids >= 0
        out[active] = u[ids[active]]
        faces.append(out)
    pressure = np.zeros(fluid.shape)
    pressure[fluid] = p
    field = np.stack(
        [
            (np.take(f, range(f.shape[d] - 1), axis=d) + np.take(f, range(1, f.shape[d]), axis=d))
            * 0.5
            for d, f in enumerate(faces)
        ],
        axis=-1,
    )
    field[~fluid] = 0.0
    q = np.stack(
        np.meshgrid(
            *[(np.arange(n) + 0.5) * s for n, s in zip(fluid.shape, h, strict=True)], indexing="ij"
        ),
        axis=-1,
    )
    return {
        "fluid": fluid,
        "coordinates_dimensionless": q,
        "velocity_dimensionless": field,
        "pressure_dimensionless": pressure,
        "face_x": faces[0],
        "face_y": faces[1],
        "face_z": faces[2],
    }


def audit(c, r, *, manufactured=False):
    _, extent, h, fluid, maps, known, K, D, rhs, bflux, boundary = _assemble(c, manufactured)
    eps = 1e-30
    if not np.array_equal(r["fluid"], fluid):
        raise ValueError("Native geometry mismatch")
    q = np.stack(
        np.meshgrid(
            *[(np.arange(n) + 0.5) * s for n, s in zip(fluid.shape, h, strict=True)], indexing="ij"
        ),
        axis=-1,
    )
    if not np.array_equal(r["coordinates_dimensionless"], q):
        raise ValueError("Native coordinates mismatch")
    u = np.empty(K.shape[0])
    faces = []
    bc = 0.0
    for d, k in enumerate(("face_x", "face_y", "face_z")):
        f = np.asarray(r[k])
        if f.shape != maps[d].shape or not np.all(np.isfinite(f)):
            raise ValueError("Invalid native face array")
        active = maps[d] >= 0
        u[maps[d][active]] = f[active]
        bc = max(bc, float(np.max(abs(f[~active] - known[d][~active]))))
        faces.append(f)
    p = np.asarray(r["pressure_dimensionless"])
    v = np.asarray(r["velocity_dimensionless"])
    if (
        p.shape != fluid.shape
        or v.shape != (*fluid.shape, 3)
        or not np.isfinite(p).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid native field array")
    if np.any(p[~fluid] != 0) or np.any(v[~fluid] != 0):
        raise ValueError("Solid-cell sentinel data was modified")
    reconstructed = np.stack(
        [
            (np.take(f, range(f.shape[d] - 1), axis=d) + np.take(f, range(1, f.shape[d]), axis=d))
            * 0.5
            for d, f in enumerate(faces)
        ],
        axis=-1,
    )
    err = float(np.max(abs(reconstructed[fluid] - v[fluid])))
    # Direct geometric face-divergence is independent of the assembled D matrix.
    local = sum(np.diff(f, axis=d) / h[d] for d, f in enumerate(faces))
    p = p[fluid]
    residual = K @ u - D.T @ p - rhs
    scale = max(
        float(np.linalg.norm(K @ u)),
        float(np.linalg.norm(D.T @ p)),
        float(np.linalg.norm(rhs)),
        eps,
    )
    dp = float(np.linalg.norm(residual) / scale)
    # Discrete mechanical work: internal dissipation + wall coupling,
    # separate boundary work; pressure work from prescribed flux and any body forcing.
    bi = boundary[:, 0].astype(int)
    w = boundary[:, 1]
    g = boundary[:, 2]
    body = rhs.copy()
    np.add.at(body, bi, -w * g)
    off = K - sparse.diags(K.diagonal())
    coo = sparse.triu(off, k=1).tocoo()
    diss = float(np.sum(-coo.data * (u[coo.row] - u[coo.col]) ** 2) + np.sum(w * (u[bi] - g) ** 2))
    work = float(u @ body - p @ bflux - np.sum(w * g * (u[bi] - g)))
    en = abs(diss - work) / max(abs(diss), abs(work), eps)
    area = h[1] * h[2]
    inlet = float(np.sum(faces[0][0]) * area)
    outlet = float(np.sum(faces[0][-1]) * area)
    vel = v[fluid]
    result = {
        "fluid_cells": int(fluid.sum()),
        "total_cells": int(fluid.size),
        "free_face_dofs": int(len(u)),
        "continuity_max": float(np.max(abs(local[fluid]))),
        "momentum_relative": dp,
        "discrete_energy_relative": float(en),
        "boundary_face_error": bc,
        "cell_replay_error": err,
        "pressure_gauge": float(abs(p.mean())),
        "flux_relative": abs(inlet - outlet) / max(abs(inlet), eps),
        "inlet_volume_m3_s": inlet * c.inlet_speed_m_s * c.length_m**2,
        "mean_speed_m_s": float(np.linalg.norm(vel, axis=1).mean() * c.inlet_speed_m_s),
        "peak_speed_m_s": float(np.linalg.norm(vel, axis=1).max() * c.inlet_speed_m_s),
        # Each staggered control volume has the uniform nondimensional volume.
        "dissipation_w": float(
            diss * np.prod(h) * c.viscosity_pa_s * c.inlet_speed_m_s**2 * c.length_m
        ),
        "reynolds": c.density_kg_m3 * c.inlet_speed_m_s * c.length_m / c.viscosity_pa_s,
    }
    if manufactured:
        exact = np.stack(
            (_inlet(q[..., 1], q[..., 2], extent), np.zeros(fluid.shape), np.zeros(fluid.shape)),
            axis=-1,
        )
        result["manufactured_velocity_l2"] = float(
            np.linalg.norm(v[fluid] - exact[fluid]) / np.linalg.norm(exact[fluid])
        )
    return result
