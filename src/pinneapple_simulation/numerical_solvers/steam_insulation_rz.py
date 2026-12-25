"""Civil steam-line solid transient axisymmetric FV, not steam hydraulics or personnel safety certification."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Axisymmetric dry concentric steel/insulation/jacket solids, constant material properties, "
    "prescribed fluid temperature and film coefficients, nonlinear diffuse grey radiation to "
    "ambient, exposed annular end faces; no steam quality, condensation, moisture, support bridges, "
    "azimuthal wind or weather CFD, field calibration, economic or contact-burn certification."
)
SIGMA = 5.670374419e-8


@dataclass(frozen=True)
class InsulationConfig:
    length_m: float = 2.0
    bore_radius_m: float = 0.078
    steel_m: float = 0.006
    insulation_m: float = 0.060
    jacket_m: float = 0.001
    insulation_k_w_mk: float = 0.045
    insulation_rho_cp_j_m3k: float = 100000.0
    steam_k: float = 453.05
    ambient_k: float = 283.15
    inner_h_w_m2k: float = 900.0
    outer_h_w_m2k: float = 12.0
    wind_variation: float = 0.25
    end_h_w_m2k: float = 8.0
    emissivity: float = 0.15
    duration_s: float = 7200.0
    ramp_s: float = 600.0
    initial_k: float = 283.15
    axial_cells: int = 24
    radial_refinement: int = 2
    steps: int = 120
    steady: bool = False

    def validate(self):
        vals = (
            self.length_m,
            self.bore_radius_m,
            self.steel_m,
            self.insulation_m,
            self.jacket_m,
            self.insulation_k_w_mk,
            self.insulation_rho_cp_j_m3k,
            self.steam_k,
            self.ambient_k,
            self.inner_h_w_m2k,
            self.outer_h_w_m2k,
            self.duration_s,
            self.initial_k,
        )
        if not np.isfinite(vals).all() or min(vals) <= 0:
            raise ValueError("positive finite geometry, properties and temperatures required")
        if not (
            0 <= self.wind_variation < 1
            and 0 <= self.emissivity <= 1
            and 0 <= self.end_h_w_m2k < 1000
            and 0 <= self.ramp_s <= self.duration_s
            and self.steam_k >= max(self.ambient_k, self.initial_k)
            and self.initial_k >= self.ambient_k
            and self.axial_cells >= 2
            and self.radial_refinement >= 1
            and self.steps >= 1
        ):
            raise ValueError("unsupported boundary or discretization")


def mesh(c):
    c.validate()
    bounds = np.cumsum([c.bore_radius_m, c.steel_m, c.insulation_m, c.jacket_m])
    counts = np.asarray([2, 8, 1]) * c.radial_refinement
    re = np.concatenate(
        [np.linspace(bounds[i], bounds[i + 1], n + 1)[:-1] for i, n in enumerate(counts)]
        + [bounds[-1:]]
    )
    ze = np.linspace(0.0, c.length_m, c.axial_cells + 1)
    r = (re[1:] + re[:-1]) / 2
    z = (ze[1:] + ze[:-1]) / 2
    material = np.repeat(np.arange(3), counts)
    k = np.asarray([45.0, c.insulation_k_w_mk, 160.0])[material]
    rhocp = np.asarray([3.8e6, c.insulation_rho_cp_j_m3k, 2.4e6])[material]
    annulus = np.pi * np.diff(re**2)
    dz = ze[1] - ze[0]
    return re, ze, r, z, material, k, rhocp, annulus, dz


def coefficients(c):
    re, ze, r, z, material, k, cp, area, dz = mesh(c)
    nz, nr = len(z), len(r)
    ids = np.arange(nz * nr).reshape(nz, nr)
    # Exact logarithmic radial half-cell resistances; axial area and distance exact.
    gr = 2 * np.pi * dz / (np.log(re[1:-1] / r[:-1]) / k[:-1] + np.log(r[1:] / re[1:-1]) / k[1:])
    gz = k * area / dz
    i = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    j = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    g = np.r_[np.tile(gr, nz), np.tile(gz, nz - 1)]
    L = coo_matrix(
        (np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(ids.size, ids.size)
    ).tocsr()
    gs = 2 * np.pi * dz / (np.log(r[0] / re[0]) / k[0] + 1 / (c.inner_h_w_m2k * re[0]))
    ga = (
        c.outer_h_w_m2k
        * (1 + c.wind_variation * np.cos(2 * np.pi * z / c.length_m))
        * 2
        * np.pi
        * re[-1]
        * dz
    )
    # Outer solid half-cell conduction and exposed end half-cell conduction in series with film.
    gouter = 2 * np.pi * dz * k[-1] / np.log(re[-1] / r[-1])
    ge = area / (dz / (2 * k) + 1 / c.end_h_w_m2k) if c.end_h_w_m2k else np.zeros(nr)
    cap = np.tile(cp * area * dz, nz)
    return ids, L, cap, gs, ga, gouter, ge


def _surface(T, c, ga, gouter, area):
    # Newton equation: solid half-cell conductive heat = convection + radiation.
    s = np.asarray(T, float).copy()
    for _ in range(12):
        residual = (
            gouter * (s - T)
            + ga * (s - c.ambient_k)
            + c.emissivity * SIGMA * area * (s**4 - c.ambient_k**4)
        )
        derivative = gouter + ga + 4 * c.emissivity * SIGMA * area * s**3
        s -= residual / derivative
    q = ga * (s - c.ambient_k) + c.emissivity * SIGMA * area * (s**4 - c.ambient_k**4)
    slope = ga + 4 * c.emissivity * SIGMA * area * s**3
    dq = gouter * slope / (gouter + slope)
    return s, q, dq


def solve(c=InsulationConfig()):
    re, ze, r, z, mat, k, cp, area, dz = mesh(c)
    ids, L, capacity, gs, ga, gouter, ge = coefficients(c)
    inner, outer = ids[:, 0], ids[:, -1]
    n = ids.size
    end = np.zeros(n)
    end[ids[0, :]] += ge
    end[ids[-1, :]] += ge
    dt = c.duration_s / c.steps
    storage = np.zeros(n) if c.steady else capacity / dt
    fixed = end.copy()
    fixed[inner] += gs
    A = L + diags(storage + fixed)
    T = np.full(n, c.initial_k)
    history = [T.reshape(ids.shape).copy()]
    surface_history = []
    rates = []
    local_residual = []
    times = (
        np.asarray([0.0, c.duration_s]) if c.steady else np.linspace(0, c.duration_s, c.steps + 1)
    )
    outer_area = 2 * np.pi * re[-1] * dz
    for time in times[1:]:
        steam = (
            c.steam_k
            if c.steady or c.ramp_s == 0
            else c.initial_k + (c.steam_k - c.initial_k) * min(time / c.ramp_s, 1)
        )
        prev = T.copy()
        rhs = storage * prev + end * c.ambient_k
        rhs[inner] += gs * steam
        for _ in range(20):
            surf, q, dq = _surface(T[outer], c, ga, gouter, outer_area)
            residual = A @ T - rhs
            residual[outer] += q
            diagonal = np.zeros(n)
            diagonal[outer] = dq
            change = spsolve(A + diags(diagonal), -residual)
            T += change
            # Stiff thin metallic layers can leave nanokelvin iteration jitter.
            # Require dimensional residual as well; independent local/global audit unchanged.
            if np.max(np.abs(change)) < 1e-7 and np.max(np.abs(residual)) < 1e-6:
                break
        else:
            raise RuntimeError("thermal nonlinear solve did not converge")
        surf, q, dq = _surface(T[outer], c, ga, gouter, outer_area)
        res = L @ T + storage * (T - prev) + end * (T - c.ambient_k)
        res[inner] -= gs * (steam - T[inner])
        res[outer] += q
        local_residual.append(np.max(np.abs(res)))
        rates.append(
            [
                np.sum(gs * (steam - T[inner])),
                np.sum(ga * (surf - c.ambient_k)),
                np.sum(c.emissivity * SIGMA * outer_area * (surf**4 - c.ambient_k**4)),
                np.dot(end, T - c.ambient_k),
                np.dot(storage, T - prev),
                steam,
            ]
        )
        history.append(T.reshape(ids.shape).copy())
        surface_history.append(surf)
    out = dict(
        radial_edges_m=re,
        axial_edges_m=ze,
        material=mat,
        temperature_k=np.asarray(history),
        outer_surface_k=np.asarray(surface_history),
        time_s=times,
        rates=np.asarray(rates),
        local_residual_w=np.asarray(local_residual),
    )
    audit(c, out)
    return out


def audit(c, out):
    """Reassemble dimensional local FV face/storage balances from archived temperatures."""
    re, ze, r, z, mat, k, cp, ar, dz = mesh(c)
    T = np.asarray(out["temperature_k"])
    times = np.asarray(out["time_s"])
    expected_times = (
        np.asarray([0.0, c.duration_s]) if c.steady else np.linspace(0, c.duration_s, c.steps + 1)
    )
    if (
        T.shape != (len(times), len(z), len(r))
        or not np.isfinite(T).all()
        or not np.array_equal(times, expected_times)
        or not np.array_equal(out["radial_edges_m"], re)
        or not np.array_equal(out["axial_edges_m"], ze)
        or not np.array_equal(out["material"], mat)
        or not np.array_equal(T[0], np.full(T.shape[1:], c.initial_k))
        or T.min() < c.ambient_k - 1e-6
        or T.max() > c.steam_k + 1e-6
    ):
        raise ValueError("native mesh/history or temperature bounds mismatch")
    dt = c.duration_s / c.steps
    qrad = 2 * np.pi * dz / (np.log(re[1:-1] / r[:-1]) / k[:-1] + np.log(r[1:] / re[1:-1]) / k[1:])
    qax = k * ar / dz
    gs = 2 * np.pi * dz / (np.log(r[0] / re[0]) / k[0] + 1 / (c.inner_h_w_m2k * re[0]))
    gouter = 2 * np.pi * dz * k[-1] / np.log(re[-1] / r[-1])
    outer_area = 2 * np.pi * re[-1] * dz
    ga = c.outer_h_w_m2k * (1 + c.wind_variation * np.cos(2 * np.pi * z / c.length_m)) * outer_area
    ge = ar / (dz / (2 * k) + 1 / c.end_h_w_m2k) if c.end_h_w_m2k else np.zeros_like(ar)
    global_error = []
    local_error = []
    rates = []
    if np.asarray(out["outer_surface_k"]).shape != (len(times) - 1, len(z)):
        raise ValueError("surface history mismatch")
    for i, t in enumerate(times[1:]):
        f = T[i + 1]
        steam = (
            c.steam_k
            if c.steady or c.ramp_s == 0
            else c.initial_k + (c.steam_k - c.initial_k) * min(t / c.ramp_s, 1)
        )
        storage = np.zeros_like(f) if c.steady else (f - T[i]) * cp * ar * dz / dt
        bal = storage.copy()
        radial = qrad * (f[:, :-1] - f[:, 1:])
        axial = qax * (f[:-1, :] - f[1:, :])
        bal[:, :-1] += radial
        bal[:, 1:] -= radial
        bal[:-1, :] += axial
        bal[1:, :] -= axial
        inner = gs * (steam - f[:, 0])
        bal[:, 0] -= inner
        s = out["outer_surface_k"][i]
        conv = ga * (s - c.ambient_k)
        rad = c.emissivity * SIGMA * outer_area * (s**4 - c.ambient_k**4)
        if (
            not np.isfinite(s).all()
            or s.min() < c.ambient_k - 1e-6
            or s.max() > c.steam_k + 1e-6
            or not np.allclose(gouter * (f[:, -1] - s), conv + rad, atol=1e-6, rtol=1e-7)
        ):
            raise ValueError("outer physical boundary residual")
        bal[:, -1] += conv + rad
        e0 = ge * (f[0] - c.ambient_k)
        e1 = ge * (f[-1] - c.ambient_k)
        bal[0] += e0
        bal[-1] += e1
        rate = [inner.sum(), conv.sum(), rad.sum(), e0.sum() + e1.sum(), storage.sum(), steam]
        rates.append(rate)
        scale = max(abs(rate[0]), sum(abs(a) for a in rate[1:5]), 1.0)
        global_error.append(abs(rate[0] - sum(rate[1:5])) / scale)
        local_error.append(np.max(np.abs(bal)) / scale)
    if (
        not np.allclose(rates, out["rates"], rtol=1e-7, atol=1e-6)
        or np.asarray(out["local_residual_w"]).shape != (len(times) - 1,)
        or not np.allclose(
            np.max(np.abs(out["local_residual_w"])),
            max(
                e * max(abs(rt[0]), sum(abs(x) for x in rt[1:5]), 1.0)
                for e, rt in zip(local_error, rates, strict=True)
            ),
            atol=1e-6,
        )
        or max(global_error) > 1e-7
        or max(local_error) > 1e-7
    ):
        raise ValueError("native independent thermal balance or rate mismatch")
    rates = np.asarray(rates)
    return {
        "max_global_energy_residual": float(max(global_error)),
        "max_local_energy_residual": float(max(local_error)),
        "final_inlet_heat_w": float(rates[-1, 0]),
        "final_outer_heat_w": float(rates[-1, 1] + rates[-1, 2]),
        "final_end_heat_w": float(rates[-1, 3]),
        "final_surface_min_k": float(out["outer_surface_k"][-1].min()),
        "final_surface_max_k": float(out["outer_surface_k"][-1].max()),
        "transient_stored_energy_j": float(rates[:, 4].sum() * dt) if not c.steady else 0.0,
        "cells": int(T[0].size),
        "steps": len(times) - 1,
    }


def analytic_steady(c):
    """Series logarithmic resistance with uniform film and adiabatic ends, no radiation."""
    if c.emissivity or c.wind_variation or c.end_h_w_m2k or not c.steady:
        raise ValueError("requires steady uniform film, no radiation or end leakage")
    a, b, d, e = np.cumsum([c.bore_radius_m, c.steel_m, c.insulation_m, c.jacket_m])
    R = (
        1 / (c.inner_h_w_m2k * a)
        + np.log(b / a) / 45
        + np.log(d / b) / c.insulation_k_w_mk
        + np.log(e / d) / 160
        + 1 / (c.outer_h_w_m2k * e)
    ) / (2 * np.pi * c.length_m)
    q = (c.steam_k - c.ambient_k) / R
    return float(q), float(c.ambient_k + q / (2 * np.pi * e * c.length_m * c.outer_h_w_m2k))
