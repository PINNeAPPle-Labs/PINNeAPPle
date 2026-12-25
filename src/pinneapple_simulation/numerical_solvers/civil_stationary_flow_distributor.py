"""Stationary civil creeping-flow distributor with two fixed outlet passages.

3D staggered face finite volume for incompressible Stokes flow: fixed
axis-aligned rectangular duct and blunt static divider, not a rotating
machine, compressor stage, airfoil, propulsion or performance optimizer.
Pressure traction is prescribed at the open normal velocity faces.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Fixed civilian laboratory viscous fluid distributor with rectangular "
    "passages, low-Re Stokes flow, pressure-traction openings and stationary "
    "walls. No compressor stage, blades, rotation, compression, gas turbine, "
    "flight performance or empirical qualification."
)


@dataclass(frozen=True)
class FlowDistributorConfig:
    length_m: float = 0.12
    height_m: float = 0.09
    width_m: float = 0.08
    viscosity_pa_s: float = 2.0
    density_kg_m3: float = 1000.0
    inlet_pressure_pa: float = 0.005
    upper_outlet_fraction: float = 0.10
    nx: int = 12
    ny: int = 12
    nz: int = 8
    divider: bool = True

    def validate(self):
        vals = (
            self.length_m,
            self.height_m,
            self.width_m,
            self.viscosity_pa_s,
            self.density_kg_m3,
            self.inlet_pressure_pa,
        )
        if not all(np.isfinite(x) and x > 0 for x in vals):
            raise ValueError("Positive finite conditions required")
        if (
            not np.isfinite(self.upper_outlet_fraction)
            or not 0 <= self.upper_outlet_fraction <= 0.25
        ):
            raise ValueError("Stationary passive outlet pressure scope")
        if not (
            0.4 <= self.height_m / self.length_m <= 1.2
            and 0.4 <= self.width_m / self.length_m <= 1.2
        ):
            raise ValueError("Outside laboratory duct geometry scope")
        if not self.divider and self.upper_outlet_fraction != 0:
            raise ValueError("Straight reference requires uniform outlet pressure")
        if (
            self.density_kg_m3 * self.inlet_pressure_pa * self.length_m**2 / self.viscosity_pa_s**2
            > 0.1
        ):
            raise ValueError("Low Reynolds pressure-scale scope")
        if (
            any(type(n) is not int for n in (self.nx, self.ny, self.nz))
            or self.nx < 6
            or self.nx % 6
            or self.ny < 6
            or self.ny % 6
            or self.nz < 4
            or self.nz % 4
        ):
            raise ValueError("Mesh must align with fixed divider")
        if self.nx * self.ny * self.nz > 24000:
            raise ValueError("Mesh size cap for sparse direct reference")


def _setup(c, fluid_mask=None):
    c.validate()
    dims = np.array((c.nx, c.ny, c.nz))
    h = np.array((1.0, c.height_m / c.length_m, c.width_m / c.length_m)) / dims
    fluid = np.ones(tuple(dims), bool)
    if fluid_mask is not None:
        from scipy.ndimage import label

        if c.divider:
            raise ValueError("Custom stationary obstacle and built-in divider are mutually exclusive")
        supplied = np.asarray(fluid_mask)
        if supplied.dtype != bool or supplied.shape != tuple(dims):
            raise ValueError("Stationary obstacle must have exact Boolean native cell geometry")
        if not np.all(supplied[0]) or not np.all(supplied[-1]) or label(supplied)[1] != 1:
            raise ValueError("Custom obstacle requires connected fluid and fully open reservoir faces")
        fluid = supplied.copy()
    elif c.divider:
        fluid[c.nx // 2 :, c.ny // 3 : c.ny // 2, :] = False
    return dims, h, fluid


def _p_open(c, j):
    if j[0] == 0:
        return 1.0
    return c.upper_outlet_fraction if j[1] >= c.ny // 2 else 0.0


def _assemble(c, fluid_mask=None):
    dims, h, fluid = _setup(c, fluid_mask)
    pids = np.full(tuple(dims), -1, int)
    pids[fluid] = np.arange(np.count_nonzero(fluid))
    maps = []
    locations = []
    total = 0
    for d in range(3):
        shape = dims.copy()
        shape[d] += 1
        ids = np.full(tuple(shape), -2, int)
        points = []
        for j in np.ndindex(tuple(shape)):
            a = np.array(j)
            b = a.copy()
            b[d] -= 1
            has_a = np.all(a < dims) and fluid[tuple(a)]
            has_b = np.all(b >= 0) and fluid[tuple(b)]
            open_norm = d == 0 and (j[0] == 0 or j[0] == dims[0]) and (has_a or has_b)
            if (has_a and has_b) or open_norm:
                ids[j] = total
                total += 1
                points.append((j, 0.5 if open_norm else 1.0))
            elif has_a or has_b:
                ids[j] = -1
        maps.append(ids)
        locations.append(points)
    rows = []
    cols = []
    vals = []
    rhs = np.zeros(total)
    boundaries = []
    for d, (ids, points) in enumerate(zip(maps, locations, strict=True)):
        for j, dual in points:
            row = ids[j]
            diag = 0.0
            if d == 0 and dual == 0.5:
                rhs[row] = (1.0 if j[0] == 0 else -1.0) * _p_open(c, j) / h[0]
            for k in range(3):
                for sign in (-1, 1):
                    nb = np.array(j)
                    nb[k] += sign
                    inside = np.all(nb >= 0) and np.all(nb < np.array(ids.shape))
                    ij = tuple(nb)
                    code = ids[ij] if inside else -2
                    val = 1 / h[k] ** 2
                    if k != d:
                        val *= dual
                    if code >= 0:
                        diag += val
                        rows.append(row)
                        cols.append(code)
                        vals.append(-val)
                    elif code == -1:
                        diag += val
                        boundaries.append((row, val))
                    elif d == 0 and k == 0 and dual == 0.5 and not inside:
                        # Natural zero axial derivative at pressure-traction face.
                        continue
                    else:
                        # Reflected zero-velocity ghost at a tangential wall.
                        diag += 2 * val
                        boundaries.append((row, 2 * val))
            rows.append(row)
            cols.append(row)
            vals.append(diag)
    K = sparse.coo_matrix((vals, (rows, cols)), shape=(total, total)).tocsr()
    dr = []
    dc = []
    dv = []
    for j in zip(*np.where(fluid), strict=True):
        row = pids[j]
        for d in range(3):
            for side, sign in ((0, -1), (1, 1)):
                f = list(j)
                f[d] += side
                code = maps[d][tuple(f)]
                if code >= 0:
                    dr.append(row)
                    dc.append(code)
                    dv.append(sign / h[d])
                elif code != -1:
                    raise RuntimeError("Disconnected cell-face topology")
    D = sparse.coo_matrix((dv, (dr, dc)), shape=(int(fluid.sum()), total)).tocsr()
    return h, fluid, maps, K, D, rhs, np.asarray(boundaries)


def _cell_velocity(faces):
    return np.stack(
        [
            0.5
            * (np.take(f, range(f.shape[d] - 1), axis=d) + np.take(f, range(1, f.shape[d]), axis=d))
            for d, f in enumerate(faces)
        ],
        axis=-1,
    )


def solve(c=FlowDistributorConfig(), *, fluid_mask=None):
    h, fluid, maps, K, D, rhs, _ = _assemble(c, fluid_mask)
    A = sparse.bmat([[K, -D.T], [-D, None]], format="csc")
    sol = spsolve(A, np.r_[rhs, np.zeros(D.shape[0])])
    if not np.isfinite(sol).all():
        raise RuntimeError("Invalid stationary Stokes solution")
    u = sol[: K.shape[0]]
    faces = []
    for ids in maps:
        f = np.zeros(ids.shape)
        active = ids >= 0
        f[active] = u[ids[active]]
        faces.append(f)
    p = np.zeros(fluid.shape)
    p[fluid] = sol[K.shape[0] :]
    vel = _cell_velocity(faces)
    vel[~fluid] = 0
    q = np.stack(
        np.meshgrid(
            *[(np.arange(n) + 0.5) * s for n, s in zip(fluid.shape, h, strict=True)], indexing="ij"
        ),
        axis=-1,
    )
    return {
        "fluid": fluid,
        "coordinates_dimensionless": q,
        "pressure_dimensionless": p,
        "velocity_dimensionless": vel,
        "face_x": faces[0],
        "face_y": faces[1],
        "face_z": faces[2],
    }


def rectangular_duct_limit(c):
    if c.divider:
        raise ValueError("Straight rectangular duct only")
    a, b = sorted((c.height_m, c.width_m))
    n = np.arange(1, 600, 2, dtype=float)
    series = np.sum(np.tanh(n * np.pi * b / (2 * a)) / n**5)
    return (
        b
        * a**3
        * c.inlet_pressure_pa
        / (12 * c.viscosity_pa_s * c.length_m)
        * (1 - 192 * a * series / (np.pi**5 * b))
    )


def audit(c, r, *, fluid_mask=None):
    h, fluid, maps, K, D, rhs, boundary = _assemble(c, fluid_mask)
    if not np.array_equal(r["fluid"], fluid):
        raise ValueError("Fluid mask mismatch")
    coords = np.stack(
        np.meshgrid(
            *[(np.arange(n) + 0.5) * s for n, s in zip(fluid.shape, h, strict=True)], indexing="ij"
        ),
        axis=-1,
    )
    if not np.array_equal(r["coordinates_dimensionless"], coords):
        raise ValueError("Geometry coordinate mismatch")
    p = np.asarray(r["pressure_dimensionless"])
    v = np.asarray(r["velocity_dimensionless"])
    if (
        p.shape != fluid.shape
        or v.shape != (*fluid.shape, 3)
        or not np.isfinite(p).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid field shapes")
    if np.any(p[~fluid] != 0) or np.any(v[~fluid] != 0):
        raise ValueError("Solid-cell sentinel tampered")
    u = np.empty(K.shape[0])
    faces = []
    bc = 0.0
    for ids, key in zip(maps, ("face_x", "face_y", "face_z"), strict=True):
        f = np.asarray(r[key])
        if f.shape != ids.shape or not np.isfinite(f).all():
            raise ValueError("Invalid face data")
        active = ids >= 0
        u[ids[active]] = f[active]
        if np.any(~active):
            bc = max(bc, float(np.max(abs(f[~active]))))
        faces.append(f)
    residual = K @ u - D.T @ p[fluid] - rhs
    mom = float(
        np.linalg.norm(residual)
        / max(np.linalg.norm(K @ u), np.linalg.norm(rhs), np.linalg.norm(D.T @ p[fluid]), 1e-30)
    )
    direct_div = sum(np.diff(f, axis=d) / h[d] for d, f in enumerate(faces))
    replay = float(np.max(abs(_cell_velocity(faces)[fluid] - v[fluid])))
    qscale = c.inlet_pressure_pa * c.length_m**3 / c.viscosity_pa_s
    area = h[1] * h[2]
    qin = float(np.sum(faces[0][0]) * area * qscale)
    lo = float(np.sum(faces[0][-1, : c.ny // 2]) * area * qscale)
    hi = float(np.sum(faces[0][-1, c.ny // 2 :]) * area * qscale)
    # Independent positive pairwise dissipation and wall contributions.
    off = K - sparse.diags(K.diagonal())
    pair = sparse.triu(off, k=1).tocoo()
    bi = boundary[:, 0].astype(int)
    diss_nd = float(
        np.sum(-pair.data * (u[pair.row] - u[pair.col]) ** 2) + np.sum(boundary[:, 1] * u[bi] ** 2)
    )
    diss = diss_nd * np.prod(h) * c.inlet_pressure_pa**2 * c.length_m**3 / c.viscosity_pa_s
    work = c.inlet_pressure_pa * (qin - c.upper_outlet_fraction * hi)
    work_rel = abs(diss - work) / max(abs(diss), abs(work), 1e-30)
    speed = np.linalg.norm(v[fluid], axis=1) * c.inlet_pressure_pa * c.length_m / c.viscosity_pa_s
    result = {
        "fluid_cells": int(fluid.sum()),
        "total_cells": int(fluid.size),
        "free_face_dofs": int(len(u)),
        "continuity_max": float(np.max(abs(direct_div[fluid]))),
        "momentum_relative": mom,
        "wall_face_error": bc,
        "cell_velocity_replay": replay,
        "work_relative": float(work_rel),
        "inlet_volume_m3_s": qin,
        "lower_outlet_m3_s": lo,
        "upper_outlet_m3_s": hi,
        "global_flux_relative": abs(qin - lo - hi) / max(abs(qin), 1e-30),
        "upper_flow_fraction": hi / max(qin, 1e-30),
        "dissipation_w": float(diss),
        "boundary_work_w": work,
        "mean_speed_m_s": float(speed.mean()),
        "peak_speed_m_s": float(speed.max()),
    }
    if not c.divider and np.all(fluid):
        exact = rectangular_duct_limit(c)
        result["straight_duct_exact_volume_m3_s"] = float(exact)
        result["straight_duct_relative"] = abs(qin - exact) / exact
    return result
