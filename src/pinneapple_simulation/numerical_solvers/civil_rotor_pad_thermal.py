"""Stationary laboratory frame of a slow rotating civilian solid brake rotor.

Finite solid annular disc, integral extended hub, two stationary finite pads;
conservative 3D cylindrical conduction, periodic rotor material heat transport,
prescribed contact heat and convective heat loss. No braking mechanics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

LIMITATIONS = (
    "Illustrative civilian passenger-car solid rotor thermal laboratory duty, slow prescribed "
    "rotation, finite solid disc/hub and two stationary sector pads. Constant thermal properties, "
    "prescribed frictional heat power/partition and contact coefficient, implicit upwind angular "
    "material heat transport, no actual vehicle deceleration, friction, contact pressure, wear, "
    "vents, caliper, thermoelastic stress, radiation or measured calibration. Not rated stopping, "
    "fade, safety assessment or qualification. Finite mesh and time diffusion affect local peaks."
)


@dataclass(frozen=True)
class CivilBrakeConfig:
    radius_m: float = 0.155
    disc_thickness_m: float = 0.022
    pad_thickness_m: float = 0.008
    hub_extension_m: float = 0.007
    rotor_k: float = 50.0
    rotor_rho: float = 7100.0
    rotor_cp: float = 500.0
    pad_k: float = 2.0
    pad_rho: float = 2200.0
    pad_cp: float = 850.0
    ambient_k: float = 295.0
    cooling_h: float = 65.0
    contact_h: float = 2500.0
    heat_power_w: float = 5000.0
    rotor_fraction: float = 0.85
    angular_speed_rad_s: float = 3.0
    duration_s: float = 20.0
    nt: int = 200
    ntheta: int = 24
    radial_refinement: int = 1
    axial_refinement: int = 1

    def validate(self):
        vals = [
            self.radius_m,
            self.disc_thickness_m,
            self.pad_thickness_m,
            self.hub_extension_m,
            self.rotor_k,
            self.rotor_rho,
            self.rotor_cp,
            self.pad_k,
            self.pad_rho,
            self.pad_cp,
            self.ambient_k,
            self.cooling_h,
            self.contact_h,
            self.heat_power_w,
            self.rotor_fraction,
            self.angular_speed_rad_s,
            self.duration_s,
        ]
        if not np.isfinite(vals).all() or min(vals) < 0:
            raise ValueError("finite nonnegative laboratory thermal inputs required")
        if not (
            0.12 <= self.radius_m <= 0.20
            and 0.012 <= self.disc_thickness_m <= 0.04
            and 0.004 <= self.pad_thickness_m <= 0.015
            and 0.003 <= self.hub_extension_m <= 0.015
            and min(
                self.rotor_k, self.rotor_rho, self.rotor_cp, self.pad_k, self.pad_rho, self.pad_cp
            )
            > 0
            and 270 <= self.ambient_k <= 330
            and self.heat_power_w <= 10000
            and 0 <= self.rotor_fraction <= 1
            and self.angular_speed_rad_s <= 8
            and 0 < self.duration_s <= 60
        ):
            raise ValueError("outside declared slow civil laboratory thermal range")
        if not (
            isinstance(self.nt, int)
            and 20 <= self.nt <= 2000
            and self.nt % 5 == 0
            and isinstance(self.ntheta, int)
            and 12 <= self.ntheta <= 96
            and self.ntheta % 6 == 0
            and all(
                isinstance(v, int) and 1 <= v <= 4
                for v in (self.radial_refinement, self.axial_refinement)
            )
        ):
            raise ValueError("unsupported mesh/time alignment")


def subdivide(edges, counts):
    return np.concatenate(
        [
            np.linspace(a, b, n + 1)[:-1]
            for a, b, n in zip(edges[:-1], edges[1:], counts, strict=True)
        ]
        + [np.asarray([edges[-1]])]
    )


def mesh(c):
    c.validate()
    # Solid ring (bore=0.22R), integral extended hub (r<=0.50R),
    # friction pad radial band 0.67R..0.94R, actual finite axial thickness.
    rf = subdivide(
        np.array([0.22, 0.50, 0.67, 0.94, 1.0]) * c.radius_m,
        np.array([1, 1, 2, 1]) * c.radial_refinement,
    )
    d = c.disc_thickness_m / 2
    p = c.pad_thickness_m
    h = d + p + c.hub_extension_m
    zf = subdivide(
        np.array([-h, -d - p, -d, d, d + p, h]), np.array([1, 1, 4, 1, 1]) * c.axial_refinement
    )
    tf = np.linspace(0, 2 * np.pi, c.ntheta + 1)
    r = (rf[1:] + rf[:-1]) / 2
    z = (zf[1:] + zf[:-1]) / 2
    theta = (tf[1:] + tf[:-1]) / 2
    rr, zz, tt = np.meshgrid(r, z, theta, indexing="ij")
    rotor = (abs(zz) < d) | (rr < 0.50 * c.radius_m)
    pad = (
        (rr > 0.67 * c.radius_m)
        & (rr < 0.94 * c.radius_m)
        & (abs(zz) > d)
        & (abs(zz) < d + p)
        & (tt < np.pi / 3)
    )
    mat = np.full(rr.shape, -1, int)
    mat[rotor] = 0
    mat[pad] = 1
    active = mat >= 0
    ids = np.full(mat.shape, -1, int)
    ids[active] = np.arange(active.sum())
    ijk = np.column_stack(np.where(active))
    vv = (
        0.5
        * (rf[1:] ** 2 - rf[:-1] ** 2)[:, None, None]
        * np.diff(zf)[None, :, None]
        * np.diff(tf)[None, None, :]
    )
    xyz = np.column_stack(
        [rr[active] * np.cos(tt[active]), rr[active] * np.sin(tt[active]), zz[active]]
    )
    capacity = vv[active] * np.where(
        mat[active] == 0, c.rotor_rho * c.rotor_cp, c.pad_rho * c.pad_cp
    )
    conductivity = np.where(mat[active] == 0, c.rotor_k, c.pad_k)
    return rf, zf, tf, mat, ids, ijk, xyz, vv[active], capacity, conductivity


def operators(c):
    geo = mesh(c)
    rf, zf, tf, mat, ids, ijk, xyz, vol, cap, k = geo
    n = len(cap)
    ny, nz, nth = mat.shape
    widths = (np.diff(rf), np.diff(zf), np.diff(tf))
    shared = []
    contacts = []
    exposed = []
    # Rotate rotor material through a stationary angular mesh. Each same
    # r,z rotor ring has identical cell capacity; upwind heat flux is periodic
    # and conservative. Pads are stationary in the laboratory frame.
    adv = []
    for a, (i, j, itheta) in enumerate(ijk):
        radius = (rf[i] + rf[i + 1]) / 2
        if mat[i, j, itheta] == 0:
            prev = ids[i, j, (itheta - 1) % nth]
            if prev < 0 or mat[i, j, (itheta - 1) % nth] != 0:
                raise ValueError("rotor ring not periodic")
            adv.append((a, prev, cap[a] * c.angular_speed_rad_s / widths[2][itheta]))
        for axis in range(3):
            for sign in (-1, 1):
                p0 = [i, j, itheta]
                p0[axis] += sign
                if axis == 2:
                    p0[2] %= nth
                outside = not (0 <= p0[0] < ny and 0 <= p0[1] < nz and 0 <= p0[2] < nth)
                b = -1 if outside else ids[tuple(p0)]
                if axis == 0:
                    area = rf[i + (sign > 0)] * widths[1][j] * widths[2][itheta]
                    da = widths[0][i] / 2
                    db = 0 if b < 0 else widths[0][p0[0]] / 2
                elif axis == 1:
                    area = 0.5 * (rf[i + 1] ** 2 - rf[i] ** 2) * widths[2][itheta]
                    da = widths[1][j] / 2
                    db = 0 if b < 0 else widths[1][p0[1]] / 2
                else:
                    area = widths[0][i] * widths[1][j]
                    da = radius * widths[2][itheta] / 2
                    db = 0 if b < 0 else radius * widths[2][p0[2]] / 2
                if b < 0:
                    exposed.append((a, area, da, axis, sign))
                elif sign > 0:
                    row = (a, b, area, da, db)
                    if mat[i, j, itheta] == mat[tuple(p0)]:
                        shared.append(row)
                    else:
                        if axis != 1:
                            raise ValueError("pad must contact rotor axial face only")
                        contacts.append(row)
    if not contacts:
        raise ValueError("missing actual rotor/pad contact")

    def matrix(engaged):
        rows = []
        cols = []
        vals = []

        def pair(a, b, g):
            rows.extend([a, a, b, b])
            cols.extend([a, b, a, b])
            vals.extend([g, -g, -g, g])

        for a, b, A, da, db in shared:
            pair(a, b, A / (da / k[a] + db / k[b]))
        h = np.zeros(n)

        def film(a, A, da):
            if c.cooling_h:
                h[a] += A / (1 / c.cooling_h + da / k[a])

        for a, A, da, _, _ in exposed:
            film(a, A, da)
        source = np.zeros(n)
        total_area = sum(q[2] for q in contacts)
        for a, b, A, da, db in contacts:
            if engaged:
                if c.contact_h:
                    pair(a, b, A / (da / k[a] + 1 / c.contact_h + db / k[b]))
                ra = a if mat[tuple(ijk[a])] == 0 else b
                pa = b if ra == a else a
                source[ra] += c.heat_power_w * c.rotor_fraction * A / total_area
                source[pa] += c.heat_power_w * (1 - c.rotor_fraction) * A / total_area
            else:
                film(a, A, da)
                film(b, A, db)
        for a, b, g in adv:
            rows.extend([a, a])
            cols.extend([a, b])
            vals.extend([g, -g])
        L = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr() + diags(h)
        return L, h, source

    return geo, matrix(False), matrix(True), contacts, exposed


def schedule(c):
    t = np.linspace(0, c.duration_s, c.nt + 1)
    frac = (t[:-1] + t[1:]) / (2 * c.duration_s)
    return t, (frac < 0.2) | ((frac >= 0.4) & (frac < 0.6))


def solve(c, *, uniform_source=False):
    geo, off, on, contacts, exposed = operators(c)
    _, _, _, mat, ids, ijk, xyz, volume, cap, _ = geo
    if uniform_source and c.cooling_h != 0:
        raise ValueError("uniform analytic heating mode requires insulation")
    time, engaged = schedule(c)
    dt = time[1]
    temp = np.zeros((len(time), len(cap)))
    systems = [off, on]
    lu = [splu((diags(cap / dt) + s[0]).tocsc()) for s in systems]
    qinput = np.zeros(c.nt)
    qambient = np.zeros(c.nt)
    for j, state in enumerate(engaged):
        L, h, source = systems[int(state)]
        if uniform_source:
            source = cap / cap.sum() * c.heat_power_w * state
        temp[j + 1] = lu[int(state)].solve(cap / dt * temp[j] + source)
        qinput[j] = source.sum()
        qambient[j] = h @ temp[j + 1]
    return {
        "radial_faces_m": geo[0],
        "axial_faces_m": geo[1],
        "theta_faces_rad": geo[2],
        "material_grid": mat,
        "cell_ijk": ijk,
        "cell_centers_m": xyz,
        "cell_volume_m3": volume,
        "capacity_j_k": cap,
        "contact_pairs": np.asarray(contacts, float),
        "time_s": time,
        "engaged": engaged,
        "temperature_rise_k": temp,
        "power_input_w": qinput,
        "ambient_loss_w": qambient,
    }


def audit(c, r, *, uniform_source=False):
    geo, off, on, contacts, exposed = operators(c)
    rf, zf, tf, mat, ids, ijk, xyz, volume, cap, _ = geo
    time, engaged = schedule(c)
    for key, value in (
        ("radial_faces_m", rf),
        ("axial_faces_m", zf),
        ("theta_faces_rad", tf),
        ("material_grid", mat),
        ("cell_ijk", ijk),
        ("cell_centers_m", xyz),
        ("cell_volume_m3", volume),
        ("capacity_j_k", cap),
        ("contact_pairs", np.asarray(contacts, float)),
        ("time_s", time),
        ("engaged", engaged),
    ):
        if not np.array_equal(r[key], value):
            raise ValueError("native geometry/schedule mismatch")
    u = np.asarray(r["temperature_rise_k"])
    if u.shape != (len(time), len(cap)) or not np.isfinite(u).all() or np.any(u[0] != 0):
        raise ValueError("invalid thermal history")
    dt = time[1]
    qi = []
    qo = []
    err = []
    for j, state in enumerate(engaged):
        L, h, source = (off, on)[int(state)]
        if uniform_source:
            source = cap / cap.sum() * c.heat_power_w * state
        qi.append(source.sum())
        qo.append(h @ u[j + 1])
        err.append(np.max(abs(cap * (u[j + 1] - u[j]) / dt + L @ u[j + 1] - source)))
    qi = np.asarray(qi)
    qo = np.asarray(qo)
    if not np.allclose(qi, r["power_input_w"], atol=1e-8, rtol=1e-10) or not np.allclose(
        qo, r["ambient_loss_w"], atol=1e-8, rtol=1e-10
    ):
        raise ValueError("native power replay mismatch")
    source_energy = dt * qi.sum()
    loss = dt * qo.sum()
    storage = cap @ u[-1]
    # Independent exact annular region and sector pad volumes.
    matcell = mat[tuple(ijk.T)]
    rotor_volume = (
        np.pi
        * c.radius_m**2
        * (
            (1 - 0.22**2) * c.disc_thickness_m
            + (0.50**2 - 0.22**2) * 2 * (c.pad_thickness_m + c.hub_extension_m)
        )
    )
    pad_volume = np.pi * c.radius_m**2 * (0.94**2 - 0.67**2) * c.pad_thickness_m / 3
    area_ref = np.pi * c.radius_m**2 * (0.94**2 - 0.67**2) / 3
    area_actual = sum(q[2] for q in contacts)
    metrics = {
        "rotor_volume_relative": float(
            abs(volume[matcell == 0].sum() - rotor_volume) / rotor_volume
        ),
        "pad_volume_relative": float(abs(volume[matcell == 1].sum() - pad_volume) / pad_volume),
        "contact_area_relative": float(abs(area_actual - area_ref) / area_ref),
        "source_energy_relative": float(
            abs(source_energy - c.heat_power_w * 0.4 * c.duration_s) / max(source_energy, 1)
        ),
        "local_power_relative": float(max(err) / max(c.heat_power_w, 1.0)),
        "global_energy_relative": float(
            abs(storage + loss - source_energy) / max(source_energy, 1.0)
        ),
        "rotor_max_k": float(c.ambient_k + u[:, matcell == 0].max()),
        "pad_max_k": float(c.ambient_k + u[:, matcell == 1].max()),
        "rotor_final_mean_k": float(
            c.ambient_k + (u[-1, matcell == 0] @ cap[matcell == 0]) / cap[matcell == 0].sum()
        ),
        "source_energy_j": float(source_energy),
        "ambient_heat_j": float(loss),
        "stored_energy_j": float(storage),
        "minimum_rise_k": float(u.min()),
        "angular_courant": float(c.angular_speed_rad_s * dt / (2 * np.pi / c.ntheta)),
    }
    if (
        max(
            metrics[k]
            for k in (
                "rotor_volume_relative",
                "pad_volume_relative",
                "contact_area_relative",
                "source_energy_relative",
                "local_power_relative",
                "global_energy_relative",
            )
        )
        > 1e-8
    ):
        raise ValueError("native rotor thermal ledger failed")
    if u.min() < -1e-8 or u.max() > 500:
        raise ValueError("outside positive-temperature illustrative duty domain")
    if uniform_source:
        exact = np.r_[0.0, np.cumsum(dt * qi / cap.sum())]
        metrics["uniform_analytic_max_error_k"] = float(np.max(abs(u - exact[:, None])))
    return metrics
