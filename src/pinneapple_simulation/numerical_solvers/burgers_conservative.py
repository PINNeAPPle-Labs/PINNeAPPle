"""Conservative fixed-endpoint viscous Burgers nodal flux solver.

Entropy-conservative quadratic flux plus minimum additional monotone
dissipation where physical viscosity on the grid is insufficient. SSPRK2
with automatically stable substeps, prescribed constant endpoint values.
The discrete ledger applies to interior nodal control volumes (dual faces
between endpoint and adjacent node), not exact continuous boundary fluxes.
The periodic operator benchmark is a different problem and is not altered.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import roots_hermite


def _flux(u, nu, dx, artificial):
    a, b = u[:-1], u[1:]
    return (a * a + a * b + b * b) / 6 - (nu / dx + artificial) * (b - a)


def _rhs(u, nu, dx, artificial):
    f = _flux(u, nu, dx, artificial)
    rhs = np.zeros_like(u)
    rhs[1:-1] = -np.diff(f) / dx
    return rhs, f


def conservative_trajectory(u0, nu, dx, times, *, max_step=None, record=False):
    """Return legacy-compatible nodal trajectory (nx, len(times)), and optional substeps.

    Constant endpoint values are inherited from the initial vector. No
    clipping, no extrapolated or fabricated time states. nu=0 is allowed as
    the conservative monotone inviscid numerical limit, not a Cole-Hopf case.
    """
    u = np.asarray(u0, dtype=float).copy()
    times = np.asarray(times, dtype=float)
    if (
        u.ndim != 1
        or len(u) < 3
        or not np.isfinite(u).all()
        or not np.isfinite(nu)
        or nu < 0
        or not np.isfinite(dx)
        or dx <= 0
    ):
        raise ValueError("Invalid Burgers grid or coefficients")
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Strictly increasing finite save times required")
    if max_step is not None and (not np.isfinite(max_step) or max_step <= 0):
        raise ValueError("Positive finite max_step required")
    umax = float(np.max(abs(u)))
    artificial = max(0.0, umax / 2 - nu / dx)
    rate = 2 * nu / dx**2 + 2 * artificial / dx + umax / dx
    cap = 0.40 / max(rate, 1e-300)
    if max_step is not None:
        cap = min(cap, max_step)
    states = [u.copy()]
    history = [u.copy()] if record else None
    dt_history = []
    indices = [0]
    steps = 0
    for interval in np.diff(times):
        n = max(1, int(np.ceil(interval / cap)))
        dt = float(interval / n)
        if steps + n > 1000000:
            raise ValueError("Burgers substep budget exceeded")
        if record and (steps + n + 1) * len(u) > 25000000:
            raise ValueError("Burgers archived substep memory budget exceeded")
        for _ in range(n):
            l0, _ = _rhs(u, nu, dx, artificial)
            stage = u + dt * l0
            l1, _ = _rhs(stage, nu, dx, artificial)
            u = u + 0.5 * dt * (l0 + l1)
            if not np.isfinite(u).all() or np.max(abs(u)) > umax + 1e-10 * max(1.0, umax):
                raise FloatingPointError("Monotone Burgers update left its admissible bound")
            if record:
                history.append(u.copy())
                dt_history.append(dt)
        steps += n
        states.append(u.copy())
        indices.append(steps)
    out = np.stack(states, axis=1)
    evidence = None
    if record:
        evidence = {
            "substep_states": np.asarray(history),
            "substep_dt": np.asarray(dt_history),
            "save_indices": np.asarray(indices),
            "artificial_flux_dissipation": np.asarray(artificial),
        }
    return out, evidence


def fixed_endpoint_initial(u0, conditions, coords, x, times, ctx=None):
    """Resolve declared scalar constant Dirichlet endpoints, failing closed.

    Time-dependent/tagged/other boundary operators are not part of this
    reference. For historical specs without boundary declarations, inherit
    fixed initial endpoint values. Sample callbacks over all saved times
    and midpoints, not just t=0.
    """
    u = np.asarray(u0, float).copy()
    declared = [c for c in conditions or () if getattr(c, "kind", None) not in ("initial", "data")]
    if not declared:
        return u
    if any(
        c.kind != "dirichlet"
        or tuple(c.fields) != ("u",)
        or c.selector_type not in ("all", "callable")
        or c.value_fn is None
        for c in declared
    ):
        raise NotImplementedError("Only scalar constant Dirichlet endpoint Burgers reference")
    ts = np.sort(np.r_[times, 0.5 * (times[:-1] + times[1:])])
    for side in (0, -1):
        X = np.zeros((len(ts), len(coords)), float)
        for j, name in enumerate(coords):
            X[:, j] = ts if name == "t" else x[side]
        assigned = np.full(len(ts), np.nan)
        for c in declared:
            mask = (
                np.ones(len(ts), bool)
                if c.selector_type == "all"
                else np.asarray(c.selector(X, ctx or {}), bool)
            )
            if mask.shape != (len(ts),):
                raise NotImplementedError("Unsupported endpoint selector shape")
            if not mask.any():
                continue
            vals = np.asarray(c.value_fn(X[mask], ctx or {}), float).reshape(-1)
            if vals.size != int(mask.sum()) or not np.isfinite(vals).all():
                raise NotImplementedError("Unsupported endpoint value shape")
            prior = assigned[mask]
            if np.any(np.isfinite(prior) & (~np.isclose(prior, vals, rtol=1e-8, atol=1e-10))):
                raise NotImplementedError("Conflicting Burgers boundary values")
            assigned[mask] = vals
        if not np.isfinite(assigned).all() or not np.allclose(
            assigned, assigned[0], rtol=1e-8, atol=1e-10
        ):
            raise NotImplementedError("Missing or time-dependent Burgers endpoint")
        if not np.isclose(u[side], assigned[0], rtol=1e-6, atol=1e-7):
            raise NotImplementedError("Incompatible initial and boundary endpoint")
        u[side] = assigned[0]
    return u


@dataclass(frozen=True)
class BurgersLedgerConfig:
    nu: float = 0.02
    amplitude: float = 1.0
    harmonic: float = 0.1
    t_end: float = 1.0
    nx: int = 129
    n_save: int = 20
    max_step: float = 0.002

    def validate(self):
        if not all(
            np.isfinite(v)
            for v in (self.nu, self.amplitude, self.harmonic, self.t_end, self.max_step)
        ):
            raise ValueError("Finite configuration required")
        if (
            not 0.003 <= self.nu <= 0.2
            or not 0 < self.amplitude <= 1.5
            or not abs(self.harmonic) <= 0.4
            or not 0 < self.t_end <= 2
            or self.max_step <= 0
        ):
            raise ValueError("Outside declared viscous reference parameter domain")
        if (
            type(self.nx) is not int
            or self.nx < 17
            or self.nx > 2049
            or self.nx % 2 != 1
            or type(self.n_save) is not int
            or not 1 <= self.n_save <= 1000
        ):
            raise ValueError("Odd symmetric grid and finite save budget required")


def initial(c, x):
    u = -c.amplitude * np.sin(np.pi * x) + c.harmonic * np.sin(2 * np.pi * x)
    return np.where(abs(x) == 1.0, 0.0, u)


def cole_hopf(c, x, t, n_nodes=256):
    """Independent heat-kernel Cole-Hopf quadrature for the two sine modes."""
    c.validate()
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    if (
        np.any(~np.isfinite(x))
        or np.any(~np.isfinite(t))
        or np.any(abs(x) > 1 + 1e-12)
        or np.any(t < 0)
    ):
        raise ValueError("Invalid exact-solution query")
    z, w = roots_hermite(n_nodes)
    # Chunked positive-kernel quadrature; log weights for small viscosity.
    keep = w > 0
    z = z[keep]
    lw = np.log(w[keep])
    xf = x.ravel()
    tf = t.ravel()
    out = np.empty(len(xf))
    for i in range(0, len(xf), 2048):
        stop = i + 2048
        xx = xf[i:stop]
        tt = tf[i:stop]
        y = xx[:, None] - np.sqrt(4 * c.nu * tt[:, None]) * z[None, :]
        e = (
            lw[None, :]
            - c.amplitude * np.cos(np.pi * y) / (2 * np.pi * c.nu)
            + c.harmonic * np.cos(2 * np.pi * y) / (4 * np.pi * c.nu)
        )
        e -= np.max(e, axis=1, keepdims=True)
        weight = np.exp(e)
        u = -c.amplitude * np.sin(np.pi * y) + c.harmonic * np.sin(2 * np.pi * y)
        pred = np.sum(weight * u, axis=1) / np.sum(weight, axis=1)
        pred = np.where(tt == 0, initial(c, xx), pred)
        out[i:stop] = np.where(abs(xx) == 1.0, 0.0, pred)
    return out.reshape(x.shape)


def solve(c=BurgersLedgerConfig()):
    c.validate()
    x = np.linspace(-1, 1, c.nx)
    t = np.linspace(0, c.t_end, c.n_save + 1)
    u, e = conservative_trajectory(
        initial(c, x), c.nu, x[1] - x[0], t, max_step=c.max_step, record=True
    )
    return {"x": x, "t": t, "u": u, **e}


def audit(c, r):
    c.validate()
    x = np.linspace(-1, 1, c.nx)
    t = np.linspace(0, c.t_end, c.n_save + 1)
    dx = x[1] - x[0]
    if not np.array_equal(r["x"], x) or not np.array_equal(r["t"], t):
        raise ValueError("Native grid mismatch")
    hist = np.asarray(r["substep_states"])
    dt = np.asarray(r["substep_dt"])
    idx = np.asarray(r["save_indices"])
    u = np.asarray(r["u"])
    if (
        hist.shape != (len(dt) + 1, c.nx)
        or idx.shape != t.shape
        or u.shape != (c.nx, len(t))
        or not np.isfinite(hist).all()
        or not np.isfinite(dt).all()
        or np.any(dt <= 0)
    ):
        raise ValueError("Native time history invalid")
    if (
        not np.issubdtype(idx.dtype, np.integer)
        or idx[0] != 0
        or idx[-1] != len(dt)
        or np.any(np.diff(idx) <= 0)
    ):
        raise ValueError("Native save index mismatch")
    if not np.array_equal(hist[idx].T, u) or not np.array_equal(hist[0], initial(c, x)):
        raise ValueError("Native initial/save state mismatch")
    time_error = float(np.max(abs(np.r_[0.0, np.cumsum(dt)][idx] - t)))
    umax = float(np.max(abs(hist[0])))
    art = max(0.0, umax / 2 - c.nu / dx)
    if float(r["artificial_flux_dissipation"]) != art:
        raise ValueError("Native numerical dissipation provenance mismatch")
    old = hist[:-1]
    new = hist[1:]

    # Independent vectorized replay of both stage face fluxes.
    def faces(q):
        a = q[:, :-1]
        b = q[:, 1:]
        return (a * a + a * b + b * b) / 6 - (c.nu / dx + art) * (b - a)

    F0 = faces(old)
    l0 = -np.diff(F0, axis=1) / dx
    stage = old.copy()
    stage[:, 1:-1] += dt[:, None] * l0
    F1 = faces(stage)
    l1 = -np.diff(F1, axis=1) / dx
    predicted = old[:, 1:-1] + 0.5 * dt[:, None] * (l0 + l1)
    recurrence = float(np.max(abs(predicted - new[:, 1:-1])))
    mass = dx * np.sum(hist[:, 1:-1], axis=1)
    mass_increment = 0.5 * dt * (F0[:, 0] - F0[:, -1] + F1[:, 0] - F1[:, -1])
    mscale = max(dx * np.sum(abs(hist[0, 1:-1])), 1e-30)
    mass_err = float(np.max(abs(np.diff(mass) - mass_increment)) / mscale)
    global_mass = float(abs(mass[-1] - mass[0] - np.sum(mass_increment)) / mscale)
    energy = 0.5 * dx * np.sum(hist[:, 1:-1] ** 2, axis=1)
    diss_rate0 = (c.nu / dx + art) * np.sum(np.diff(old, axis=1) ** 2, axis=1)
    diss_rate1 = (c.nu / dx + art) * np.sum(np.diff(stage, axis=1) ** 2, axis=1)
    physical_rate0 = c.nu / dx * np.sum(np.diff(old, axis=1) ** 2, axis=1)
    physical_rate1 = c.nu / dx * np.sum(np.diff(stage, axis=1) ** 2, axis=1)
    diss = 0.5 * dt * (diss_rate0 + diss_rate1)
    physical = 0.5 * dt * (physical_rate0 + physical_rate1)
    defect = dx * dt**2 / 8 * np.sum((l0 - l1) ** 2, axis=1)
    # Zero-endpoint energy balance; for generic nonzero endpoints the solver
    # still conserves numerical flux, but this particular audit is fixed-wall.
    escale = max(energy[0], 1e-30)
    eerr = float(np.max(abs(np.diff(energy) + diss - defect)) / escale)
    global_energy = float(abs(energy[-1] - energy[0] + np.sum(diss) - np.sum(defect)) / escale)
    xx, tt = np.meshgrid(x, t, indexing="ij")
    exact = cole_hopf(c, xx, tt)
    exact2 = cole_hopf(c, xx, tt, n_nodes=384)
    return {
        "internal_steps": int(len(dt)),
        "max_substep": float(dt.max()),
        "time_axis_error": time_error,
        "recurrence_max": recurrence,
        "mass_step_relative": mass_err,
        "mass_global_relative": global_mass,
        "energy_step_relative": eerr,
        "energy_global_relative": global_energy,
        "initial_energy": float(energy[0]),
        "final_energy": float(energy[-1]),
        "physical_viscous_energy": float(np.sum(physical)),
        "artificial_energy": float(np.sum(diss - physical)),
        "rk_energy_defect": float(np.sum(defect)),
        "energy_growth_relative": float(max(0.0, np.diff(energy).max()) / escale),
        "boundary_max": float(np.max(abs(hist[:, [0, -1]]))),
        "maximum_bound_violation": float(max(0.0, np.max(abs(hist)) - umax)),
        "odd_symmetry_max": float(np.max(abs(hist + hist[:, ::-1]))),
        "exact_relative_l2": float(np.linalg.norm(u - exact) / np.linalg.norm(exact)),
        "exact_final_relative_l2": float(
            np.linalg.norm(u[:, -1] - exact[:, -1]) / np.linalg.norm(exact[:, -1])
        ),
        "cole_hopf_quadrature_relative": float(
            np.linalg.norm(exact2 - exact) / np.linalg.norm(exact2)
        ),
        "artificial_flux_dissipation": float(art),
    }
