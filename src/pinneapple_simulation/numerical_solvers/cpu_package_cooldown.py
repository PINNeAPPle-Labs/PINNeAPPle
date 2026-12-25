"""Conforming 3-D CPU package, TIMs, spreader and extruded fin transient heat.

Stationary solid finite volumes with prescribed ambient films, not airflow CFD.
Illustrative material properties, no commercial product thermal qualification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized, spsolve

MATERIALS = ("silicon", "tim_lower", "copper", "tim_upper", "al_base", "al_fin")
K = np.array([130.0, 3.0, 385.0, 4.0, 205.0, 205.0])
RHOCP = np.array(
    [2330 * 700.0, 2500 * 900.0, 8960 * 385.0, 2500 * 900.0, 2700 * 900.0, 2700 * 900.0]
)


@dataclass(frozen=True)
class CPUCooldown:
    width_m: float = 0.064
    length_m: float = 0.064
    die_m: float = 0.014
    spreader_m: float = 0.032
    die_thickness_m: float = 0.0007
    tim_lower_m: float = 0.00015
    spreader_thickness_m: float = 0.002
    tim_upper_m: float = 0.00015
    base_thickness_m: float = 0.004
    fin_height_m: float = 0.028
    fin_thickness_m: float = 0.002
    fins: int = 5
    contact_m2k_w: float = 2e-5
    ambient_k: float = 295.0
    film_fin_w_m2k: float = 45.0
    film_package_w_m2k: float = 8.0
    power_w: float = 38.0
    heat_s: float = 60.0
    cool_s: float = 90.0
    refinement: int = 1
    heat_steps: int = 60
    cool_steps: int = 90
    slab_control: bool = False

    def validate(self):
        positive = (
            self.width_m,
            self.length_m,
            self.die_m,
            self.spreader_m,
            self.die_thickness_m,
            self.tim_lower_m,
            self.spreader_thickness_m,
            self.tim_upper_m,
            self.base_thickness_m,
            self.fin_height_m,
            self.fin_thickness_m,
            self.ambient_k,
            self.heat_s,
            self.cool_s,
        )
        nonnegative = (
            self.contact_m2k_w,
            self.film_fin_w_m2k,
            self.film_package_w_m2k,
            self.power_w,
        )
        if (
            not np.isfinite((*positive, *nonnegative)).all()
            or min(positive) <= 0
            or min(nonnegative) < 0
            or not self.die_m < self.spreader_m < min(self.width_m, self.length_m)
            or self.fins < 2
            or self.fin_thickness_m >= self.width_m / self.fins
            or self.refinement < 1
            or self.heat_steps < 1
            or self.cool_steps < 1
        ):
            raise ValueError("Invalid finite CPU package configuration")


def _edges(bounds, n):
    a = np.array(sorted(set(bounds)))
    # Avoid floating point duplicate planes from geometrically coincident faces.
    a = a[np.r_[True, np.diff(a) > 1e-12]]
    return np.concatenate(
        [np.linspace(lo, hi, n + 1)[:-1] for lo, hi in zip(a[:-1], a[1:], strict=True)] + [a[-1:]]
    )


def grid(c):
    c.validate()
    w, length, d, s = c.width_m, c.length_m, c.die_m, c.spreader_m
    z = np.r_[
        0,
        np.cumsum(
            [
                c.die_thickness_m,
                c.tim_lower_m,
                c.spreader_thickness_m,
                c.tim_upper_m,
                c.base_thickness_m,
                c.fin_height_m,
            ]
        ),
    ]
    fc = (np.arange(c.fins) + 0.5) * w / c.fins - w / 2
    fin_faces = np.r_[fc - c.fin_thickness_m / 2, fc + c.fin_thickness_m / 2]
    m = c.refinement
    if c.slab_control:
        xe, ye = np.array([-w / 2, w / 2]), np.array([-length / 2, length / 2])
    else:
        xe = _edges([-w / 2, w / 2, -d / 2, d / 2, -s / 2, s / 2, *fin_faces], m)
        ye = _edges([-length / 2, length / 2, -d / 2, d / 2, -s / 2, s / 2], m)
    ze = np.concatenate(
        [np.linspace(z[j], z[j + 1], n * m + 1)[:-1] for j, n in enumerate((1, 1, 1, 1, 2, 5))]
        + [z[-1:]]
    )
    edges = (xe, ye, ze)
    widths = tuple(np.diff(e) for e in edges)
    centers = tuple((e[:-1] + e[1:]) / 2 for e in edges)
    xx, yy, zz = np.meshgrid(*centers, indexing="ij")
    material = np.full(xx.shape, -1, int)
    for j in range(6):
        zone = (zz >= z[j]) & (zz < z[j + 1])
        if not c.slab_control:
            if j <= 1:
                zone &= (abs(xx) < d / 2) & (abs(yy) < d / 2)
            elif j <= 3:
                zone &= (abs(xx) < s / 2) & (abs(yy) < s / 2)
            elif j == 5:
                zone &= np.min(abs(xx[..., None] - fc), axis=-1) < c.fin_thickness_m / 2
        material[zone] = j
    active = material >= 0
    ids = np.full(active.shape, -1, int)
    ids[active] = np.arange(active.sum())
    points = np.column_stack((xx[active], yy[active], zz[active]))
    sizes = np.column_stack([a[active] for a in np.meshgrid(*widths, indexing="ij")])
    mat = material[active]
    volume = np.prod(sizes, axis=1)
    return dict(
        x_edges_m=xe,
        y_edges_m=ye,
        z_edges_m=ze,
        region_grid=material,
        cell_index=ids,
        points_m=points,
        cell_size_m=sizes,
        material_id=mat,
        volume_m3=volume,
    )


def assemble(c, mesh):
    ids = mesh["cell_index"]
    points = mesh["points_m"]
    sizes = mesh["cell_size_m"]
    mat = mesh["material_id"]
    vol = mesh["volume_m3"]
    n = len(mat)
    edges = []
    resistance = []
    area = []
    inter = []
    film = []
    boundary_points = []
    boundary_normals = []
    boundary_cells = []
    boundary_areas = []
    for idx in np.argwhere(ids >= 0):
        key = tuple(idx)
        p = ids[key]
        for a in range(3):
            face_area = vol[p] / sizes[p, a]
            for direction in (-1, 1):
                near = idx.copy()
                near[a] += direction
                j = ids[tuple(near)] if np.all(near >= 0) and np.all(near < ids.shape) else -1
                if j >= 0:
                    if direction < 0:
                        continue
                    contact = (
                        c.contact_m2k_w if mat[p] != mat[j] and {mat[p], mat[j]} != {4, 5} else 0.0
                    )
                    rt = sizes[p, a] / (2 * K[mat[p]]) + sizes[j, a] / (2 * K[mat[j]]) + contact
                    edges.append((p, j))
                    resistance.append(rt)
                    area.append(face_area)
                    inter.append(contact)
                else:
                    # Exterior of solid union. In slab control all faces other
                    # than the upper tip are insulated for exact series limit.
                    h = c.film_fin_w_m2k if mat[p] >= 4 else c.film_package_w_m2k
                    if c.slab_control and not (a == 2 and direction == 1 and mat[p] == 5):
                        h = 0.0
                    # Bottom die assumed insulated even for the actual assembly.
                    if mat[p] == 0 and a == 2 and direction == -1:
                        h = 0.0
                    gf = face_area / (sizes[p, a] / (2 * K[mat[p]]) + 1 / h) if h > 0 else 0.0
                    normal = np.zeros(3)
                    normal[a] = direction
                    boundary_points.append(points[p] + normal * sizes[p, a] / 2)
                    boundary_normals.append(normal)
                    boundary_cells.append(p)
                    boundary_areas.append(face_area)
                    film.append(gf)
    e = np.array(edges, int)
    rr = np.array(resistance)
    aa = np.array(area)
    contact = np.array(inter)
    g = aa / rr
    fcells = np.array(boundary_cells, int)
    fg = np.array(film)
    diag = np.bincount(e.ravel(), weights=np.repeat(g, 2), minlength=n) + np.bincount(
        fcells, weights=fg, minlength=n
    )
    matrix = coo_matrix(
        (
            np.r_[diag, -g, -g],
            (np.r_[np.arange(n), e[:, 0], e[:, 1]], np.r_[np.arange(n), e[:, 1], e[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    cap = vol * RHOCP[mat]
    source = np.where(mat == 0, vol, 0.0)
    source /= source.sum()
    return dict(
        matrix=matrix,
        capacity_j_k=cap,
        source_fraction=source,
        edge_cells=e,
        edge_area_m2=aa,
        edge_resistance_m2k_w=rr,
        contact_resistance_m2k_w=contact,
        edge_conductance_w_k=g,
        boundary_cells=fcells,
        boundary_area_m2=np.array(boundary_areas),
        boundary_points_m=np.array(boundary_points),
        boundary_normals=np.array(boundary_normals),
        film_conductance_w_k=fg,
    )


def solve(c):
    mesh = grid(c)
    m = assemble(c, mesh)
    cap = m["capacity_j_k"]
    a = m["matrix"]
    f = m["source_fraction"]
    rise = np.zeros(len(cap))
    history = [rise]
    power = []
    time = [0.0]
    ambient = []
    contacts = []
    for duration, steps, p in ((c.heat_s, c.heat_steps, c.power_w), (c.cool_s, c.cool_steps, 0.0)):
        dt = duration / steps
        integrate = factorized((a + diags(cap / dt)).tocsc())
        for _ in range(steps):
            rise = integrate(cap / dt * rise + p * f)
            if not np.isfinite(rise).all():
                raise ValueError("Nonfinite solid thermal state")
            history.append(rise)
            power.append(p)
            time.append(time[-1] + dt)
            ambient.append(float(np.dot(m["film_conductance_w_k"], rise[m["boundary_cells"]])))
            e = m["edge_cells"]
            contacts.append(m["edge_conductance_w_k"] * (rise[e[:, 0]] - rise[e[:, 1]]))
    result = {
        **mesh,
        **{k: v for k, v in m.items() if k != "matrix"},
        "time_s": np.array(time),
        "power_w": np.array(power),
        "temperature_rise_k": np.array(history),
        "ambient_loss_w": np.array(ambient),
        "edge_flux_w": np.array(contacts),
    }
    return result


def audit(c, r):
    mesh = grid(c)
    m = assemble(c, mesh)
    for k, v in {**mesh, **{k: v for k, v in m.items() if k != "matrix"}}.items():
        if not np.array_equal(v, r[k]):
            raise ValueError(f"Native geometry/system mismatch: {k}")
    t = r["time_s"]
    p = r["power_w"]
    z = r["temperature_rise_k"]
    dt = np.diff(t)
    expected_dt = np.r_[
        np.full(c.heat_steps, c.heat_s / c.heat_steps),
        np.full(c.cool_steps, c.cool_s / c.cool_steps),
    ]
    expected_p = np.r_[np.full(c.heat_steps, c.power_w), np.zeros(c.cool_steps)]
    if (
        z.shape != (len(expected_dt) + 1, len(m["capacity_j_k"]))
        or not np.isfinite(z).all()
        or not np.array_equal(z[0], np.zeros(z.shape[1]))
        or t[0] != 0
        or not np.allclose(dt, expected_dt, rtol=1e-12, atol=1e-12)
        or not np.array_equal(p, expected_p)
    ):
        raise ValueError("Invalid thermal time/source archive")
    e = m["edge_cells"]
    flux = m["edge_conductance_w_k"] * (z[1:, e[:, 0]] - z[1:, e[:, 1]])
    heat = z[1:, m["boundary_cells"]] * m["film_conductance_w_k"]
    if not np.allclose(flux, r["edge_flux_w"], rtol=1e-10, atol=1e-11) or not np.allclose(
        heat.sum(axis=1), r["ambient_loss_w"], rtol=1e-10, atol=1e-11
    ):
        raise ValueError("Native conduction or ambient flux mismatch")
    cap = m["capacity_j_k"]
    stored = z @ cap
    # Assemble dimensional face divergence independently without sparse matrix.
    local = cap * np.diff(z, axis=0) / dt[:, None] - p[:, None] * m["source_fraction"]
    for j, (left, right) in enumerate(e):
        local[:, left] += flux[:, j]
        local[:, right] -= flux[:, j]
    for j, cell in enumerate(m["boundary_cells"]):
        local[:, cell] += heat[:, j]
    input_j = float(p @ dt)
    ambient_j = float(heat.sum(axis=1) @ dt)
    budget = max(input_j, 1.0)
    mask = m["contact_resistance_m2k_w"] > 0
    contact_drop = flux[:, mask] * m["contact_resistance_m2k_w"][mask] / m["edge_area_m2"][mask]
    # Quantify distinct material volumes and independently compare CAD primitives.
    w, length, d, s = c.width_m, c.length_m, c.die_m, c.spreader_m
    areas = np.array([d * d, d * d, s * s, s * s, w * length, c.fins * c.fin_thickness_m * length])
    if c.slab_control:
        areas[:] = w * length
    exact = areas * np.array(
        [
            c.die_thickness_m,
            c.tim_lower_m,
            c.spreader_thickness_m,
            c.tim_upper_m,
            c.base_thickness_m,
            c.fin_height_m,
        ]
    )
    native = np.bincount(mesh["material_id"], weights=mesh["volume_m3"], minlength=6)
    die = z[:, mesh["material_id"] == 0]
    return {
        "local_residual_relative": float(np.max(abs(local)) / max(c.power_w, 1.0)),
        "energy_residual_relative": float(abs(stored[-1] + ambient_j - input_j) / budget),
        "energy_step_relative": float(
            np.max(abs(np.diff(stored) + dt * heat.sum(axis=1) - dt * p)) / budget
        ),
        "volume_relative": float(np.max(abs(native - exact) / exact)),
        "negative_rise_k": float(max(0.0, -np.min(z))),
        "input_j": input_j,
        "ambient_j": ambient_j,
        "stored_end_j": float(stored[-1]),
        "peak_die_rise_k": float(die.max()),
        "final_die_rise_k": float(die[-1].max()),
        "peak_contact_jump_k": float(np.max(abs(contact_drop))) if contact_drop.size else 0.0,
        "cells": int(len(cap)),
        "steps": int(len(dt)),
    }


def slab_limit(c):
    """Independent exact planar steady temperature for uniform die volume heat.

    Same full-width layer geometry and top film, no lateral/bottom losses.
    Quadratic source profile in silicon, piecewise linear above, interface
    temperature jumps. This is a separate mathematical control, not product data.
    """
    if not c.slab_control or c.film_fin_w_m2k <= 0 or c.power_w <= 0:
        raise ValueError("Slab control requires positive power and top film")
    mesh = grid(c)
    m = assemble(c, mesh)
    approx = spsolve(m["matrix"], c.power_w * m["source_fraction"])
    thick = np.array(
        [
            c.die_thickness_m,
            c.tim_lower_m,
            c.spreader_thickness_m,
            c.tim_upper_m,
            c.base_thickness_m,
            c.fin_height_m,
        ]
    )
    h = c.film_fin_w_m2k
    q = c.power_w / (c.width_m * c.length_m)
    base = np.r_[0, np.cumsum(thick)]
    exact = np.empty_like(approx)
    for i, (r, z) in enumerate(zip(mesh["material_id"], mesh["points_m"][:, 2], strict=True)):
        upper_res = (
            np.sum(thick[r + 1 :] / K[r + 1 :])
            + c.contact_m2k_w * sum(j < 4 for j in range(r, 5))
            + 1 / h
        )
        if r == 0:
            exact[i] = q * (upper_res + (thick[0] ** 2 - z * z) / (2 * K[0] * thick[0]))
        else:
            exact[i] = q * (upper_res + (base[r + 1] - z) / K[r])
    return {
        "relative_l2": float(np.linalg.norm(approx - exact) / np.linalg.norm(exact)),
        "peak_native_k": float(approx.max()),
        "peak_exact_k": float(exact.max()),
    }
