"""Civil electronics plate-fin conjugate 3D FV with resolved fully-developed duct velocity."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Steady dry air, constant properties, laminar fully-developed rectangular channels with prescribed "
    "mean flow, no developing momentum, manifold or fan curve, no radiation, no buoyancy, no "
    "turbulent CFD or electronic component qualification. Conjugate solid/air temperature using "
    "actual cell fluxes, prescribed heater patch and TIM contact resistance; adiabatic shroud."
)
RHO = 1.16
MU = 1.85e-5
CP = 1007.0
KA = 0.0265


@dataclass(frozen=True)
class PlateFinConfig:
    length_m: float = 0.09
    gap_m: float = 0.005
    fin_thickness_m: float = 0.0015
    fin_height_m: float = 0.025
    base_thickness_m: float = 0.005
    fins: int = 7
    heater_m: float = 0.025
    power_w: float = 25.0
    air_inlet_k: float = 303.15
    mean_velocity_m_s: float = 2.0
    metal_k_w_mk: float = 205.0
    tim_m2k_w: float = 1e-5
    fin_contact_m2k_w: float = 0.0
    ambient_h_w_m2k: float = 5.0
    nx: int = 12
    ny: int = 6
    nz_gap: int = 3
    nz_fin: int = 1
    ny_base: int = 2
    velocity_refinement: int = 8

    def validate(self):
        vals = [
            self.length_m,
            self.gap_m,
            self.fin_thickness_m,
            self.fin_height_m,
            self.base_thickness_m,
            self.heater_m,
            self.power_w,
            self.air_inlet_k,
            self.mean_velocity_m_s,
            self.metal_k_w_mk,
        ]
        width = self.fins * self.fin_thickness_m + (self.fins - 1) * self.gap_m
        dh = 2 * self.gap_m * self.fin_height_m / (self.gap_m + self.fin_height_m)
        if (
            not np.isfinite(vals).all()
            or min(vals) <= 0
            or not (
                self.fins >= 3
                and self.heater_m <= min(self.length_m, width)
                and self.tim_m2k_w >= 0
                and self.fin_contact_m2k_w >= 0
                and self.ambient_h_w_m2k >= 0
                and min(
                    self.nx,
                    self.ny,
                    self.nz_gap,
                    self.nz_fin,
                    self.ny_base,
                    self.velocity_refinement,
                )
                >= 1
                and RHO * self.mean_velocity_m_s * dh / MU < 2000
            )
        ):
            raise ValueError(
                "invalid solid geometry, material or subcritical laminar channel domain"
            )


def duct_velocity(width, height, ny, nz, mean_speed):
    """No-slip cross-sectional FV Poisson (-mu laplace u = dP/dx); pressure gradient from specified flow."""
    dy = height / ny
    dz = width / nz
    ids = np.arange(ny * nz).reshape(ny, nz)
    ii = []
    jj = []
    vv = []
    diag = np.zeros(ids.size)
    for i in range(ny):
        for j in range(nz):
            a = ids[i, j]
            for di, dj, g in (
                (-1, 0, MU * dz / dy),
                (1, 0, MU * dz / dy),
                (0, -1, MU * dy / dz),
                (0, 1, MU * dy / dz),
            ):
                b, c = i + di, j + dj
                if 0 <= b < ny and 0 <= c < nz:
                    ii.append(a)
                    jj.append(ids[b, c])
                    vv.append(-g)
                    diag[a] += g
                else:
                    diag[a] += 2 * g
    ii.extend(range(ids.size))
    jj.extend(range(ids.size))
    vv.extend(diag)
    A = coo_matrix((vv, (ii, jj)), shape=(ids.size, ids.size)).tocsr()
    unit = spsolve(A, np.full(ids.size, dy * dz))
    gradient = mean_speed / unit.mean()
    u = (unit * gradient).reshape(ids.shape)
    return u, float(gradient)


def rectangular_reference(width, height, mean_speed):
    """Independent exact rectangular duct conductance Fourier series, odd terms."""
    a, b = sorted((width, height))
    odd = np.arange(1, 1000, 2, dtype=float)
    factor = 1.0 - 192 * a / (np.pi**5 * b) * np.sum(np.tanh(odd * np.pi * b / (2 * a)) / odd**5)
    return float(12 * MU * mean_speed / (a * a * factor))


def grid(c):
    c.validate()
    xe = np.linspace(0, c.length_m, c.nx + 1)
    ye = np.r_[
        np.linspace(-c.base_thickness_m, 0, c.ny_base + 1)[:-1],
        np.linspace(0, c.fin_height_m, c.ny + 1),
    ]
    ze = [0.0]
    fin = []
    r = 0.0
    for j in range(c.fins):
        ze.extend(r + np.linspace(0, c.fin_thickness_m, c.nz_fin + 1)[1:])
        fin.extend([True] * c.nz_fin)
        r += c.fin_thickness_m
        if j < c.fins - 1:
            ze.extend(r + np.linspace(0, c.gap_m, c.nz_gap + 1)[1:])
            fin.extend([False] * c.nz_gap)
            r += c.gap_m
    ze = np.asarray(ze)
    shape = (len(xe) - 1, len(ye) - 1, len(ze) - 1)
    solid = np.broadcast_to(np.asarray(fin)[None, None, :], shape).copy()
    solid[:, : c.ny_base, :] = True
    v = np.zeros(shape)
    ref = c.velocity_refinement
    fine, grad = duct_velocity(
        c.gap_m, c.fin_height_m, c.ny * ref, c.nz_gap * ref, c.mean_velocity_m_s
    )
    # Cell-average projection of fine cross-section; exact integrated volumetric flux.
    u = fine.reshape(c.ny, ref, c.nz_gap, ref).mean(axis=(1, 3))
    for j in range(c.fins - 1):
        k = (j + 1) * c.nz_fin + j * c.nz_gap
        v[:, c.ny_base :, k : k + c.nz_gap] = u
    return xe, ye, ze, solid, v, grad, fine


def _heater(c, xe, ze):
    x0 = (xe[-1] - c.heater_m) / 2
    z0 = (ze[-1] - c.heater_m) / 2
    ax = np.maximum(0, np.minimum(xe[1:], x0 + c.heater_m) - np.maximum(xe[:-1], x0))
    az = np.maximum(0, np.minimum(ze[1:], z0 + c.heater_m) - np.maximum(ze[:-1], z0))
    return np.outer(ax, az) * c.power_w / c.heater_m**2


def coefficients(c, xe, ye, ze, solid, v):
    widths = [np.diff(x) for x in (xe, ye, ze)]
    ids = np.arange(solid.size).reshape(solid.shape)
    k = np.where(solid, c.metal_k_w_mk, KA)
    links = []
    # Every internal face with thermal resistance in series; conservative advection only fluid-fluid x faces.
    for axis in range(3):
        sl = [slice(None)] * 3
        sr = [slice(None)] * 3
        sl[axis] = slice(None, -1)
        sr[axis] = slice(1, None)
        sl, sr = tuple(sl), tuple(sr)
        a, b = ids[sl].ravel(), ids[sr].ravel()
        ia, ib = np.unravel_index(a, solid.shape), np.unravel_index(b, solid.shape)
        area = np.ones(len(a))
        for ax in range(3):
            if ax != axis:
                area *= widths[ax][ia[ax]]
        resist = widths[axis][ia[axis]] / (2 * k[sl].ravel()) + widths[axis][ib[axis]] / (
            2 * k[sr].ravel()
        )
        if axis == 1:
            contact = (ia[1] == c.ny_base - 1) & solid[sl].ravel() & solid[sr].ravel()
            resist += contact * c.fin_contact_m2k_w
        g = area / resist
        adv = (
            RHO * CP * area * v[sl].ravel() * (~solid[sl].ravel()) * (~solid[sr].ravel())
            if axis == 0
            else np.zeros(len(a))
        )
        links.append((a, b, g, adv))
    # Inlet conduction and enthalpy, outlet only enthalpy. External base side convection.
    inlet = ids[0][~solid[0]]
    outlet = ids[-1][~solid[-1]]
    iy, iz = np.where(~solid[0])
    ar = widths[1][iy] * widths[2][iz]
    inlet_cond = KA * ar / (widths[0][0] / 2)
    air_adv = RHO * CP * ar * v[0][~solid[0]]
    hside = np.zeros(solid.size)
    if c.ambient_h_w_m2k:
        for j in (0, solid.shape[2] - 1):
            area = widths[0][:, None] * widths[1][None, : c.ny_base]
            hside[ids[:, : c.ny_base, j].ravel()] += (
                area / (widths[2][j] / (2 * c.metal_k_w_mk) + 1 / c.ambient_h_w_m2k)
            ).ravel()
    heat = np.zeros(solid.size)
    heat[ids[:, 0, :].ravel()] = _heater(c, xe, ze).ravel()
    return links, inlet, outlet, inlet_cond, air_adv, hside, heat


def solve(c=PlateFinConfig()):
    xe, ye, ze, solid, v, grad, fine = grid(c)
    links, inlet, outlet, inlet_cond, air_adv, hside, heat = coefficients(c, xe, ye, ze, solid, v)
    N = solid.size
    diag = hside.copy()
    diag[inlet] += inlet_cond
    diag[outlet] += air_adv
    ii = []
    jj = []
    val = []
    for a, b, g, adv in links:
        np.add.at(diag, a, g + adv)
        np.add.at(diag, b, g)
        ii.extend([a, b])
        jj.extend([b, a])
        val.extend([-g, -g - adv])
    # Solve temperature rise above inlet to avoid cancellation in energy ledger.
    ii.append(np.arange(N))
    jj.append(np.arange(N))
    val.append(diag)
    mat = coo_matrix(
        (np.concatenate(val), (np.concatenate(ii), np.concatenate(jj))), shape=(N, N)
    ).tocsr()
    rise = spsolve(mat, heat).reshape(solid.shape)
    out = dict(
        x_edges_m=xe,
        y_edges_m=ye,
        z_edges_m=ze,
        solid=solid,
        velocity_m_s=v,
        temperature_k=rise + c.air_inlet_k,
        pressure_gradient_pa_m=np.asarray(grad),
        duct_velocity_fine_m_s=fine,
    )
    audit(c, out)
    return out


def audit(c, out):
    """Reassemble cell heat balance, duct momentum, boundary fluxes and TIM source from raw arrays."""
    xe, ye, ze, solid, v_expected, grad_expected, fine_expected = grid(c)
    T = np.asarray(out["temperature_k"])
    v = np.asarray(out["velocity_m_s"])
    grad = float(out["pressure_gradient_pa_m"])
    if (
        not all(
            np.array_equal(out[name], arr)
            for name, arr in (
                ("x_edges_m", xe),
                ("y_edges_m", ye),
                ("z_edges_m", ze),
                ("solid", solid),
            )
        )
        or T.shape != solid.shape
        or not np.isfinite(T).all()
        or T.min() < c.air_inlet_k - 1e-6
        or not np.allclose(v, v_expected, atol=1e-9, rtol=1e-8)
        or not np.allclose(out["duct_velocity_fine_m_s"], fine_expected, atol=1e-9, rtol=1e-8)
        or abs(grad - grad_expected) > 1e-7
    ):
        raise ValueError("native conjugate geometry, velocity or thermal domain mismatch")
    links, inlet, outlet, inlet_cond, air_adv, hside, heat = coefficients(c, xe, ye, ze, solid, v)
    rise = (T - c.air_inlet_k).ravel()
    bal = hside * rise - heat
    for a, b, g, adv in links:
        flux = g * (rise[a] - rise[b]) + adv * rise[a]
        np.add.at(bal, a, flux)
        np.add.at(bal, b, -flux)
    bal[inlet] += inlet_cond * rise[inlet]
    bal[outlet] += air_adv * rise[outlet]
    qout = float(np.dot(air_adv, rise[outlet]))
    qin = float(np.dot(inlet_cond, rise[inlet]))
    qside = float(np.dot(hside, rise))
    total = abs(heat.sum() - qout - qin - qside) / c.power_w
    local = np.max(np.abs(bal)) / c.power_w
    # Independent direct discrete Poisson momentum residual on a channel cross-section.
    u = np.asarray(out["duct_velocity_fine_m_s"])
    ref = c.velocity_refinement
    dy = c.fin_height_m / (c.ny * ref)
    dz = c.gap_m / (c.nz_gap * ref)
    projected = u.reshape(c.ny, ref, c.nz_gap, ref).mean(axis=(1, 3))
    if not np.allclose(
        projected, v[0, c.ny_base :, c.nz_fin : c.nz_fin + c.nz_gap], rtol=1e-9, atol=1e-10
    ):
        raise ValueError("fine velocity conservative projection mismatch")
    lap = np.zeros_like(u)
    lap[:-1] += (u[1:] - u[:-1]) / dy**2
    lap[1:] += (u[:-1] - u[1:]) / dy**2
    lap[0] -= 2 * u[0] / dy**2
    lap[-1] -= 2 * u[-1] / dy**2
    lap[:, :-1] += (u[:, 1:] - u[:, :-1]) / dz**2
    lap[:, 1:] += (u[:, :-1] - u[:, 1:]) / dz**2
    lap[:, 0] -= 2 * u[:, 0] / dz**2
    lap[:, -1] -= 2 * u[:, -1] / dz**2
    momentum = np.max(np.abs(-MU * lap - grad)) / grad
    flow = float(u.sum() * dy * dz * (c.fins - 1))
    expected = c.mean_velocity_m_s * c.gap_m * c.fin_height_m * (c.fins - 1)
    flowerr = abs(flow - expected) / expected
    if total > 1e-8 or local > 1e-8 or momentum > 1e-8 or flowerr > 1e-8:
        raise ValueError("conjugate thermal or flow conservation screen failed")
    patch = _heater(c, xe, ze) > 0
    baseface = T[:, 0, :] + c.power_w / c.heater_m**2 * (
        np.diff(ye)[0] / (2 * c.metal_k_w_mk) + c.tim_m2k_w
    )
    exact_grad = rectangular_reference(c.gap_m, c.fin_height_m, c.mean_velocity_m_s)
    return {
        "thermal_global_relative": float(total),
        "thermal_local_relative": float(local),
        "momentum_relative": float(momentum),
        "flow_relative": float(flowerr),
        "air_convective_heat_w": qout,
        "inlet_conductive_loss_w": qin,
        "side_heat_w": qside,
        "source_peak_k": float(np.max(baseface[patch])),
        "max_solid_k": float(np.max(T[solid])),
        "air_mass_mean_outlet_k": float(c.air_inlet_k + qout / air_adv.sum()),
        "pressure_drop_pa": float(grad * c.length_m),
        "analytic_pressure_drop_pa": float(exact_grad * c.length_m),
        "analytic_pressure_relative_error": float(abs(grad - exact_grad) / exact_grad),
        "flow_m3_s": flow,
        "cells": int(T.size),
        "duct_velocity_cells_per_channel": int(u.size),
    }


def fin_limit(length, thickness, k, h, base_temperature, ambient, n):
    """Independent 1D constant-h insulated-tip fin FV vs textbook cosh solution, not full CHT."""
    dx = length / n
    # Per unit fin width; heat leaves two broad faces.
    G = k * thickness / dx
    diagonal = np.full(n, 2 * G + 2 * h * dx)
    diagonal[0] += G
    diagonal[-1] -= G
    M = np.diag(diagonal) + np.diag(np.full(n - 1, -G), 1) + np.diag(np.full(n - 1, -G), -1)
    rhs = np.zeros(n)
    rhs[0] = 2 * G * (base_temperature - ambient)
    T = np.linalg.solve(M, rhs)
    m = np.sqrt(2 * h / (k * thickness))
    x = (np.arange(n) + 0.5) * dx
    ref = (base_temperature - ambient) * np.cosh(m * (length - x)) / np.cosh(m * length)
    return float(np.linalg.norm(T - ref) / np.linalg.norm(ref))
