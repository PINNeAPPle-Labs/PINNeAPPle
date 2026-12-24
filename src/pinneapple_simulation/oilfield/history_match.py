"""Synthetic 2-D two-phase reservoir history matching (civil oil/water).
Conservative Darcy finite volumes with known facies, rate injection and
equal rate production; pressure is gauge-fixed at the producer cell.
No gravity, capillarity, compressibility, gas phase or field calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LIMITATIONS = (
    "Synthetic horizontal 2-D incompressible immiscible oil/water, known facies, homogeneous "
    "porosity and fluid properties; Corey mobilities, pressure gauge at a rate producer, no "
    "wellbore/Peaceman model, gravity, capillarity, compressibility, gas, PVT or field calibration. "
    "Two inferred permeability parameters only; local covariance is not a posterior or reserves estimate."
)
CHANNELS = (
    "injector_overpressure_bar",
    "monitor_overpressure_bar",
    "producer_watercut",
    "channel_monitor_sw",
    "flank_monitor_sw",
)
BOUNDS = np.log(np.array([[0.30, 0.6], [3.0, 12.0]]))
NOMINAL = np.log(np.array([1.0, 1.5]))


@dataclass(frozen=True)
class HistoryMatchConfig:
    nx: int = 8
    ny: int = 5
    length_m: float = 300.0
    width_m: float = 180.0
    thickness_m: float = 8.0
    porosity: float = 0.20
    water_viscosity_pa_s: float = 0.001
    oil_viscosity_pa_s: float = 0.004
    rate_m3_s: float = 0.022
    reference_pressure_pa: float = 20e6
    initial_water: float = 0.20
    reports: int = 12
    report_days: float = 5.0
    calibration_reports: int = 7
    cfl: float = 0.7

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("finite inputs required")
        for name in ("nx", "ny", "reports", "calibration_reports"):
            if type(getattr(self, name)) is not int:
                raise ValueError("grid and report counts must be integers")
        if (
            self.nx < 4
            or self.ny < 3
            or self.nx * self.ny > 2000
            or not 2 <= self.calibration_reports < self.reports
        ):
            raise ValueError("grid or calibration window outside scope")
        if (
            min(
                self.length_m,
                self.width_m,
                self.thickness_m,
                self.porosity,
                self.water_viscosity_pa_s,
                self.oil_viscosity_pa_s,
                self.rate_m3_s,
                self.reference_pressure_pa,
                self.report_days,
            )
            <= 0
        ):
            raise ValueError("positive physical dimensions/properties required")
        if not 0 < self.porosity < 1 or not 0 <= self.initial_water < 1 or not 0 < self.cfl <= 1:
            raise ValueError("invalid porosity, saturation or CFL")

    @property
    def pore_volume_cell(self):
        return self.porosity * self.length_m * self.width_m * self.thickness_m / (self.nx * self.ny)

    @property
    def rate_schedule(self):
        # Predeclared operational control, known during forecasting. A new
        # schedule after the calibration boundary deliberately shifts regime.
        early = np.resize(np.array([0.8, 1.0, 0.9]), self.calibration_reports)
        late = np.resize(np.array([1.18, 0.75, 1.05]), self.reports - self.calibration_reports)
        return self.rate_m3_s * np.r_[early, late]

    @property
    def injector(self):
        return self.ny // 2

    @property
    def producer(self):
        return (self.nx - 1) * self.ny + self.ny // 2


def phys_params(log_params):
    x = np.asarray(log_params, dtype=float)
    if (
        x.shape != (2,)
        or not np.isfinite(x).all()
        or np.any(x < BOUNDS[0] - 1e-12)
        or np.any(x > BOUNDS[1] + 1e-12)
    ):
        raise ValueError("log permeability scale/contrast outside declared bounds")
    return np.exp(x)


def permeability(c, log_params):
    base, contrast = phys_params(log_params)
    x = (np.arange(c.nx) + 0.5) / c.nx
    y = (np.arange(c.ny) + 0.5) / c.ny
    facies = np.zeros((c.nx, c.ny), dtype=bool)
    facies[:, c.ny // 2] = True
    known = 1.0 + 0.15 * np.sin(2 * np.pi * x)[:, None] * np.cos(2 * np.pi * y)[None, :]
    return base * 1e-12 * known * np.where(facies, contrast, 1.0), facies


def face_geometry(c):
    ids = np.arange(c.nx * c.ny).reshape(c.nx, c.ny)
    dx, dy = c.length_m / c.nx, c.width_m / c.ny
    left = np.r_[ids[:-1, :].ravel(), ids[:, :-1].ravel()]
    right = np.r_[ids[1:, :].ravel(), ids[:, 1:].ravel()]
    coeff = np.r_[
        np.full((c.nx - 1) * c.ny, c.thickness_m * dy / dx),
        np.full(c.nx * (c.ny - 1), c.thickness_m * dx / dy),
    ]
    return left, right, coeff


def mobilities(c, s):
    w = s * s / c.water_viscosity_pa_s
    o = (1 - s) ** 2 / c.oil_viscosity_pa_s
    return w + o, w / (w + o)


def pressure_flux(c, k, s, rate, faces):
    """TPFA on harmonic total cell conductivity, with exact gauge elimination."""
    i, j, geo = faces
    total, _ = mobilities(c, s)
    cell = k * total
    T = geo * 2 * cell[i] * cell[j] / (cell[i] + cell[j])
    n = len(s)
    rows = np.r_[i, j, i, j]
    cols = np.r_[i, j, j, i]
    A = coo_matrix((np.r_[T, T, -T, -T], (rows, cols)), shape=(n, n)).tocsr()
    rhs = np.zeros(n)
    rhs[c.injector] = rate
    rhs[c.producer] = -rate
    mask = np.arange(n) != c.producer
    p = np.zeros(n)
    p[mask] = spsolve(A[mask][:, mask], rhs[mask])
    flux = T * (p[i] - p[j])
    divergence = np.bincount(i, weights=flux, minlength=n) - np.bincount(
        j, weights=flux, minlength=n
    )
    residual = float(np.max(np.abs(divergence - rhs)) / rate)
    if not np.isfinite(p).all() or residual > 1e-8 or p.min() < -1e-4:
        raise RuntimeError("native pressure balance failed")
    return p, flux, residual


@dataclass(frozen=True)
class HistoryMatchResult:
    config: HistoryMatchConfig
    log_params: np.ndarray
    permeability_m2: np.ndarray
    facies: np.ndarray
    time_s: np.ndarray
    saturation: np.ndarray
    pressure_pa: np.ndarray
    report_rate_m3_s: np.ndarray
    report_face_flux_m3_s: np.ndarray
    step_time_s: np.ndarray
    step_rate_m3_s: np.ndarray
    step_producer_sw: np.ndarray
    step_water_out_m3_s: np.ndarray
    water_in_m3: np.ndarray
    water_out_m3: np.ndarray
    oil_out_m3: np.ndarray
    relative_water_residual: np.ndarray
    relative_oil_residual: np.ndarray
    max_relative_pressure_residual: float

    def diagnostics(self):
        return {
            "native_steps": len(self.step_rate_m3_s),
            "water_closure": float(np.abs(self.relative_water_residual).max()),
            "oil_closure": float(np.abs(self.relative_oil_residual).max()),
            "pressure_flux_closure": self.max_relative_pressure_residual,
            "injected_water_m3": float(self.water_in_m3[-1]),
            "produced_water_m3": float(self.water_out_m3[-1]),
            "produced_oil_m3": float(self.oil_out_m3[-1]),
            "final_watercut": float(observation_values(self)[-1, 2]),
            "limitations": LIMITATIONS,
            "validated": False,
        }


def simulate_history(config=None, log_params=NOMINAL, *, n_reports=None):
    """Sequential pressure/transport FV; each phase is conserved without clipping."""
    c = HistoryMatchConfig() if config is None else config
    if not isinstance(c, HistoryMatchConfig):
        raise TypeError("config must be HistoryMatchConfig")
    x = np.asarray(log_params, dtype=float)
    K, facies = permeability(c, x)
    k = K.ravel()
    n = len(k)
    if n_reports is None:
        n_reports = c.reports
    if type(n_reports) is not int or not 1 <= n_reports <= c.reports:
        raise ValueError("invalid report horizon")
    faces = face_geometry(c)
    i, j, _ = faces
    s = np.full(n, c.initial_water)
    pv = c.pore_volume_cell
    r = c.oil_viscosity_pa_s / c.water_viscosity_pa_s
    # Global bound on derivative of Corey fractional flow.
    bound = max(1.0, 0.5 * r / ((r / (1 + r)) ** 2))
    rate0 = c.rate_schedule[0]
    p, q, pres = pressure_flux(c, k, s, rate0, faces)
    times, ss, pp, rr, qq = [0.0], [s.copy()], [p + c.reference_pressure_pa], [rate0], [q.copy()]
    st, step_rate, step_sw, step_out = [0.0], [], [], []
    wi, wo, oo = [0.0], [0.0], [0.0]
    cum_in, cum_w, cum_o = 0.0, 0.0, 0.0
    duration = c.report_days * 86400.0
    for report in range(n_reports):
        rate = float(c.rate_schedule[report])
        end = (report + 1) * duration
        t = report * duration
        while t < end - 1e-7:
            if len(st) > 250000:
                raise RuntimeError("native work budget exhausted")
            p, q, pr = pressure_flux(c, k, s, rate, faces)
            pres = max(pres, pr)
            _, f = mobilities(c, s)
            outflow = np.bincount(i, weights=np.maximum(q, 0.0), minlength=n) + np.bincount(
                j, weights=np.maximum(-q, 0.0), minlength=n
            )
            outflow[c.producer] += rate
            dt = min(end - t, c.cfl * pv / (max(outflow) * bound))
            up = np.where(q >= 0, i, j)
            qw = q * f[up]
            net = np.bincount(j, weights=qw, minlength=n) - np.bincount(i, weights=qw, minlength=n)
            water_out = rate * f[c.producer]
            net[c.injector] += rate
            net[c.producer] -= water_out
            step_rate.append(rate)
            step_sw.append(s[c.producer])
            step_out.append(water_out)
            s = s + dt * net / pv
            if not np.isfinite(s).all() or s.min() < -1e-10 or s.max() > 1.0 + 1e-10:
                raise RuntimeError("phase bounds failed; no clipping")
            t += dt
            st.append(t)
            cum_in += dt * rate
            cum_w += dt * water_out
            cum_o += dt * (rate - water_out)
        p, q, pr = pressure_flux(c, k, s, rate, faces)
        pres = max(pres, pr)
        times.append(end)
        ss.append(s.copy())
        pp.append(p + c.reference_pressure_pa)
        rr.append(rate)
        qq.append(q.copy())
        wi.append(cum_in)
        wo.append(cum_w)
        oo.append(cum_o)
    ss, wi, wo, oo = map(np.asarray, (ss, wi, wo, oo))
    delta = (ss.sum(axis=1) - ss[0].sum()) * pv
    scale = np.maximum(n * pv, wi)
    rw = (delta - wi + wo) / scale
    ro = (-delta + oo) / scale
    if max(np.abs(rw).max(), np.abs(ro).max()) > 1e-9:
        raise RuntimeError("native phase balance failed")
    return HistoryMatchResult(
        c,
        x,
        K,
        facies,
        np.asarray(times),
        ss.reshape(-1, c.nx, c.ny),
        np.asarray(pp).reshape(-1, c.nx, c.ny),
        np.asarray(rr),
        np.asarray(qq),
        np.asarray(st),
        np.asarray(step_rate),
        np.asarray(step_sw),
        np.asarray(step_out),
        wi,
        wo,
        oo,
        rw,
        ro,
        pres,
    )


def observation_values(result):
    c = result.config
    s = result.saturation.reshape(len(result.time_s), -1)
    p = result.pressure_pa.reshape(len(result.time_s), -1)
    _, f = mobilities(c, s)
    monitor = (c.nx // 2) * c.ny + c.ny // 2
    flank = (c.nx // 2) * c.ny
    return np.column_stack(
        (
            (p[:, c.injector] - c.reference_pressure_pa) / 1e5,
            (p[:, flank] - c.reference_pressure_pa) / 1e5,
            f[:, c.producer],
            s[:, monitor],
            s[:, flank],
        )
    )


@dataclass(frozen=True)
class HistoryObservations:
    report_indices: np.ndarray
    values: np.ndarray
    sigma: np.ndarray


def synthetic_observations(result, *, seed=17, sigma=(0.12, 0.12, 0.015, 0.015, 0.015)):
    std = np.asarray(sigma, dtype=float)
    if std.shape != (len(CHANNELS),) or np.any(std <= 0) or not np.isfinite(std).all():
        raise ValueError("positive observation uncertainty by channel required")
    truth = observation_values(result)[1:]
    rng = np.random.default_rng(seed)
    return HistoryObservations(
        np.arange(1, len(truth) + 1), truth + rng.normal(size=truth.shape) * std, std
    )


def split_observations(observations, end_report):
    m = observations.report_indices <= end_report
    return (
        HistoryObservations(
            observations.report_indices[m].copy(),
            observations.values[m].copy(),
            observations.sigma.copy(),
        ),
        HistoryObservations(
            observations.report_indices[~m].copy(),
            observations.values[~m].copy(),
            observations.sigma.copy(),
        ),
    )


def weighted_rmse(pred, obs):
    return float(np.sqrt(np.mean(((pred - obs.values) / obs.sigma) ** 2)))


def fit_history(c, calibration, *, starts=3, max_nfev=28):
    """Bounded multi-start weighted least squares on early data ONLY.

    The forward solver is explicitly truncated at the calibration horizon.
    Future observations cannot enter this method, even if passed by mistake.
    Local log-parameter covariance derives from the weighted Jacobian; no
    posterior claim, no held-out selection or retuning.
    """
    expected = np.arange(1, c.calibration_reports + 1)
    if (
        not np.array_equal(calibration.report_indices, expected)
        or calibration.values.shape != (len(expected), len(CHANNELS))
        or calibration.sigma.shape != (len(CHANNELS),)
        or np.any(calibration.sigma <= 0)
        or not np.isfinite(calibration.values).all()
        or not np.isfinite(calibration.sigma).all()
    ):
        raise ValueError(
            "fit accepts exactly the predeclared calibration report indices and finite observations"
        )
    if (
        type(starts) is not int
        or not 1 <= starts <= 12
        or type(max_nfev) is not int
        or max_nfev < 1
    ):
        raise ValueError("invalid multi-start budget")

    def residual(x):
        r = simulate_history(c, x, n_reports=c.calibration_reports)
        return ((observation_values(r)[1:] - calibration.values) / calibration.sigma).ravel()

    initial = [NOMINAL.copy()]
    rng = np.random.default_rng(174)
    for _ in range(starts - 1):
        initial.append(rng.uniform(BOUNDS[0] + 0.05, BOUNDS[1] - 0.05))
    fits = []
    results = []
    for x0 in initial:
        fit = least_squares(
            residual,
            x0,
            bounds=(BOUNDS[0], BOUNDS[1]),
            max_nfev=max_nfev,
            diff_step=1e-3,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
        )
        fits.append(fit)
        results.append(
            {
                "start": x0.tolist(),
                "estimate": fit.x.tolist(),
                "weighted_rmse": float(np.sqrt(np.mean(fit.fun**2))),
                "nfev": fit.nfev,
                "converged": bool(fit.success),
            }
        )
    best = min(fits, key=lambda f: np.dot(f.fun, f.fun))
    J = best.jac
    singular = np.linalg.svd(J, compute_uv=False)
    rank = int(np.linalg.matrix_rank(J))
    covariance = np.linalg.pinv(J.T @ J) if rank == 2 else None
    return {
        "log_estimate": best.x.tolist(),
        "physical_estimate": phys_params(best.x).tolist(),
        "calibration_rmse": float(np.sqrt(np.mean(best.fun**2))),
        "starts": results,
        "calibration_report_indices": expected.tolist(),
        "holdout_used_for_selection": False,
        "jacobian_singular_values": singular.tolist(),
        "jacobian_rank": rank,
        "jacobian_condition": float(singular[0] / singular[-1]) if rank == 2 else None,
        "local_log_covariance": covariance.tolist() if covariance is not None else None,
        "local_log_std": np.sqrt(np.diag(covariance)).tolist() if covariance is not None else None,
        "uncertainty_note": "Local linearized weighted-Jacobian covariance under assumed independent noise, not a posterior.",
    }


def evaluate_history(c, log_estimate, calibration, holdout):
    """Frozen estimate and nominal baseline evaluated on a distinct future period."""
    if not np.array_equal(
        holdout.report_indices, np.arange(c.calibration_reports + 1, c.reports + 1)
    ):
        raise ValueError("holdout indices are not the declared future window")
    fitted = simulate_history(c, log_estimate)
    baseline = simulate_history(c, NOMINAL)
    f, b = observation_values(fitted), observation_values(baseline)
    return (
        fitted,
        baseline,
        {
            "calibration_rmse": weighted_rmse(f[calibration.report_indices], calibration),
            "baseline_calibration_rmse": weighted_rmse(b[calibration.report_indices], calibration),
            "heldout_rmse": weighted_rmse(f[holdout.report_indices], holdout),
            "baseline_heldout_rmse": weighted_rmse(b[holdout.report_indices], holdout),
            "heldout_report_indices": holdout.report_indices.tolist(),
            "heldout_channel_rmse": dict(
                zip(
                    CHANNELS,
                    np.sqrt(
                        np.mean((f[holdout.report_indices] - holdout.values) ** 2, axis=0)
                    ).tolist(),
                    strict=True,
                )
            ),
            "baseline_heldout_channel_rmse": dict(
                zip(
                    CHANNELS,
                    np.sqrt(
                        np.mean((b[holdout.report_indices] - holdout.values) ** 2, axis=0)
                    ).tolist(),
                    strict=True,
                )
            ),
            "heldout_used_for_selection": False,
            "field_validation": False,
        },
    )
